#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/scan_kernel.cu
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

constexpr int BLOCK_SIZE = 256;
constexpr int ITEMS_PER_THREAD = 4;
constexpr int TILE_SIZE = BLOCK_SIZE * ITEMS_PER_THREAD;  // 1024

__device__ __forceinline__ int64_t find_seg_id(
    const int64_t* __restrict__ offsets,
    int64_t S,
    int64_t idx
) {
    int64_t lo = 1;
    int64_t hi = S + 1;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (offsets[mid] <= idx) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo - 1;
}

__device__ __forceinline__ void warp_and_block_seg_scan(
    float& v0, float& v1, float& v2, float& v3,
    int f0, int f1, int f2, int f3,
    float* s_warp_v,
    int* s_warp_f
) {
    if (!f1) v1 += v0;
    if (!f2) v2 += v1;
    if (!f3) v3 += v2;

    int any_head = f0 | f1 | f2 | f3;
    float wv = v3;
    int wf = any_head;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        float pv = __shfl_up_sync(0xffffffffu, wv, offset);
        int pf = __shfl_up_sync(0xffffffffu, wf, offset);
        if (lane >= offset) {
            if (!wf) wv += pv;
            wf |= pf;
        }
    }

    if (lane == 31) {
        s_warp_v[warp_id] = wv;
        s_warp_f[warp_id] = wf;
    }
    __syncthreads();

    if (warp_id == 0) {
        float tv = (lane < 8) ? s_warp_v[lane] : 0.0f;
        int tf = (lane < 8) ? s_warp_f[lane] : 1;
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            float pv = __shfl_up_sync(0xffffffffu, tv, offset);
            int pf = __shfl_up_sync(0xffffffffu, tf, offset);
            if (lane >= offset && lane < 8) {
                if (!tf) tv += pv;
                tf |= pf;
            }
        }
        if (lane < 8) {
            s_warp_v[lane] = tv;
            s_warp_f[lane] = tf;
        }
    }
    __syncthreads();

    float warp_carry = (warp_id > 0) ? s_warp_v[warp_id - 1] : 0.0f;
    float left_v = __shfl_up_sync(0xffffffffu, wv, 1);
    int left_f = __shfl_up_sync(0xffffffffu, wf, 1);
    float thread_carry = (lane == 0) ? warp_carry : (left_v + (left_f ? 0.0f : warp_carry));

    if (!f0) {
        v0 += thread_carry;
        if (!f1) {
            v1 += thread_carry;
            if (!f2) {
                v2 += thread_carry;
                if (!f3) {
                    v3 += thread_carry;
                }
            }
        }
    }
}

// Primary tile scan directly from CSR offsets (ZERO seg_ids[N] allocation!).
__global__ void seg_tile_scan_offsets_kernel(
    const float* __restrict__ in_vals,
    const int64_t* __restrict__ offsets,
    float* __restrict__ out_vals,
    float* __restrict__ block_totals,
    int64_t* __restrict__ block_sids,
    int64_t N,
    int64_t S,
    int64_t val_stride
) {
    __shared__ int64_t s_seg_bounds[2];
    __shared__ uint8_t s_head[TILE_SIZE];
    __shared__ float s_warp_v[8];
    __shared__ int s_warp_f[8];

    int tid = threadIdx.x;
    int64_t block_start = static_cast<int64_t>(blockIdx.x) * TILE_SIZE;
    int64_t block_end = min(block_start + TILE_SIZE, N);
    int valid_len = static_cast<int>(block_end - block_start);

    if (tid == 0) {
        s_seg_bounds[0] = find_seg_id(offsets, S, block_start);
        s_seg_bounds[1] = find_seg_id(offsets, S, block_end - 1);
    }
    __syncthreads();

    int64_t seg_start = s_seg_bounds[0];
    int64_t seg_end = s_seg_bounds[1];
    int local_base = tid * ITEMS_PER_THREAD;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (val_stride == 1 && local_base + 4 <= valid_len &&
        ((reinterpret_cast<uintptr_t>(in_vals + block_start + local_base) & 15) == 0)) {
        float4 tmp = *reinterpret_cast<const float4*>(in_vals + block_start + local_base);
        v0 = tmp.x;
        v1 = tmp.y;
        v2 = tmp.z;
        v3 = tmp.w;
    } else {
        if (local_base + 0 < valid_len) v0 = in_vals[(block_start + local_base + 0) * val_stride];
        if (local_base + 1 < valid_len) v1 = in_vals[(block_start + local_base + 1) * val_stride];
        if (local_base + 2 < valid_len) v2 = in_vals[(block_start + local_base + 2) * val_stride];
        if (local_base + 3 < valid_len) v3 = in_vals[(block_start + local_base + 3) * val_stride];
    }

    int f0 = 0, f1 = 0, f2 = 0, f3 = 0;
    if (seg_start == seg_end) {
        f0 = (tid == 0) ? 1 : 0;
    } else {
        s_head[local_base + 0] = (tid == 0) ? 1 : 0;
        s_head[local_base + 1] = 0;
        s_head[local_base + 2] = 0;
        s_head[local_base + 3] = 0;
        __syncthreads();

        // Only mark non-empty segments (offsets[s+1] > offsets[s]), guaranteeing unique positions & zero WAW races.
        for (int64_t s = seg_start + 1 + tid; s <= seg_end; s += BLOCK_SIZE) {
            int64_t pos = offsets[s];
            if (pos > block_start && pos < block_end && offsets[s + 1] > pos) {
                s_head[pos - block_start] = 1;
            }
        }
        __syncthreads();

        f0 = s_head[local_base + 0];
        f1 = s_head[local_base + 1];
        f2 = s_head[local_base + 2];
        f3 = s_head[local_base + 3];
    }

    warp_and_block_seg_scan(v0, v1, v2, v3, f0, f1, f2, f3, s_warp_v, s_warp_f);

    if (local_base + 4 <= valid_len) {
        *reinterpret_cast<float4*>(out_vals + block_start + local_base) = make_float4(v0, v1, v2, v3);
    } else {
        if (local_base + 0 < valid_len) out_vals[block_start + local_base + 0] = v0;
        if (local_base + 1 < valid_len) out_vals[block_start + local_base + 1] = v1;
        if (local_base + 2 < valid_len) out_vals[block_start + local_base + 2] = v2;
        if (local_base + 3 < valid_len) out_vals[block_start + local_base + 3] = v3;
    }

    int last_local = valid_len - 1;
    if (local_base <= last_local && last_local < local_base + 4) {
        int rem = last_local - local_base;
        float last_v = (rem == 0) ? v0 : ((rem == 1) ? v1 : ((rem == 2) ? v2 : v3));
        block_totals[blockIdx.x] = last_v;
        block_sids[blockIdx.x] = seg_end;
    }
}

// Carry propagation using CSR offsets directly: O(1) per block, skips blocks with no active carry!
__global__ void seg_add_carry_offsets_kernel(
    float* __restrict__ out_vals,
    const int64_t* __restrict__ offsets,
    const float* __restrict__ block_prefix,
    const int64_t* __restrict__ block_sids,
    int64_t N
) {
    if (blockIdx.x == 0) return;
    int64_t block_start = static_cast<int64_t>(blockIdx.x) * TILE_SIZE;
    int64_t carry_sid = block_sids[blockIdx.x - 1];
    int64_t carry_end = offsets[carry_sid + 1];
    if (block_start >= carry_end) return;

    float carry_val = block_prefix[blockIdx.x - 1];
    int64_t limit = min(min(block_start + TILE_SIZE, N), carry_end);
    int64_t idx = block_start + static_cast<int64_t>(threadIdx.x) * ITEMS_PER_THREAD;

    if (idx + 4 <= limit) {
        float4 v = *reinterpret_cast<float4*>(out_vals + idx);
        v.x += carry_val;
        v.y += carry_val;
        v.z += carry_val;
        v.w += carry_val;
        *reinterpret_cast<float4*>(out_vals + idx) = v;
    } else {
        if (idx + 0 < limit) out_vals[idx + 0] += carry_val;
        if (idx + 1 < limit) out_vals[idx + 1] += carry_val;
        if (idx + 2 < limit) out_vals[idx + 2] += carry_val;
        if (idx + 3 < limit) out_vals[idx + 3] += carry_val;
    }
}

// Block-level recursive segmented scan over small (num_blocks) arrays keyed by block_sids.
__global__ void seg_tile_scan_sids_kernel(
    const float* __restrict__ in_vals,
    const int64_t* __restrict__ seg_ids,
    float* __restrict__ out_vals,
    float* __restrict__ block_totals,
    int64_t* __restrict__ block_sids,
    int64_t M
) {
    __shared__ float s_warp_v[8];
    __shared__ int s_warp_f[8];

    int tid = threadIdx.x;
    int64_t block_start = static_cast<int64_t>(blockIdx.x) * TILE_SIZE;
    int64_t block_end = min(block_start + TILE_SIZE, M);
    int valid_len = static_cast<int>(block_end - block_start);
    int local_base = tid * ITEMS_PER_THREAD;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    int64_t s0 = -1, s1 = -1, s2 = -1, s3 = -1;
    int64_t sprev = (local_base > 0 && local_base < valid_len) ? seg_ids[block_start + local_base - 1] : -2;

    if (local_base + 0 < valid_len) { v0 = in_vals[block_start + local_base + 0]; s0 = seg_ids[block_start + local_base + 0]; }
    if (local_base + 1 < valid_len) { v1 = in_vals[block_start + local_base + 1]; s1 = seg_ids[block_start + local_base + 1]; }
    if (local_base + 2 < valid_len) { v2 = in_vals[block_start + local_base + 2]; s2 = seg_ids[block_start + local_base + 2]; }
    if (local_base + 3 < valid_len) { v3 = in_vals[block_start + local_base + 3]; s3 = seg_ids[block_start + local_base + 3]; }

    int f0 = (tid == 0) ? 1 : ((local_base + 0 < valid_len && s0 != sprev) ? 1 : 0);
    int f1 = (local_base + 1 < valid_len && s1 != s0) ? 1 : 0;
    int f2 = (local_base + 2 < valid_len && s2 != s1) ? 1 : 0;
    int f3 = (local_base + 3 < valid_len && s3 != s2) ? 1 : 0;

    warp_and_block_seg_scan(v0, v1, v2, v3, f0, f1, f2, f3, s_warp_v, s_warp_f);

    if (local_base + 0 < valid_len) out_vals[block_start + local_base + 0] = v0;
    if (local_base + 1 < valid_len) out_vals[block_start + local_base + 1] = v1;
    if (local_base + 2 < valid_len) out_vals[block_start + local_base + 2] = v2;
    if (local_base + 3 < valid_len) out_vals[block_start + local_base + 3] = v3;

    int last_local = valid_len - 1;
    if (local_base <= last_local && last_local < local_base + 4) {
        int rem = last_local - local_base;
        float last_v = (rem == 0) ? v0 : ((rem == 1) ? v1 : ((rem == 2) ? v2 : v3));
        int64_t last_s = (rem == 0) ? s0 : ((rem == 1) ? s1 : ((rem == 2) ? s2 : s3));
        block_totals[blockIdx.x] = last_v;
        block_sids[blockIdx.x] = last_s;
    }
}

__global__ void seg_add_carry_sids_kernel(
    float* __restrict__ out_vals,
    const int64_t* __restrict__ seg_ids,
    const float* __restrict__ block_prefix,
    const int64_t* __restrict__ block_sids,
    int64_t M
) {
    if (blockIdx.x == 0) return;
    int64_t carry_sid = block_sids[blockIdx.x - 1];
    float carry_val = block_prefix[blockIdx.x - 1];
    int64_t base = static_cast<int64_t>(blockIdx.x) * TILE_SIZE + static_cast<int64_t>(threadIdx.x) * ITEMS_PER_THREAD;
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        int64_t idx = base + i;
        if (idx < M && seg_ids[idx] == carry_sid) {
            out_vals[idx] += carry_val;
        }
    }
}

void recursive_scan_sids(
    const float* in_vals,
    const int64_t* seg_ids,
    float* out_vals,
    int64_t M,
    c10::cuda::CUDAStream stream,
    const c10::TensorOptions& fopts,
    const c10::TensorOptions& iopts
) {
    if (M <= 0) return;
    int64_t num_blocks = (M + TILE_SIZE - 1) / TILE_SIZE;
    auto block_totals = torch::empty({num_blocks}, fopts);
    auto block_sids = torch::empty({num_blocks}, iopts);

    seg_tile_scan_sids_kernel<<<static_cast<unsigned int>(num_blocks), BLOCK_SIZE, 0, stream>>>(
        in_vals, seg_ids, out_vals,
        block_totals.data_ptr<float>(),
        block_sids.data_ptr<int64_t>(),
        M
    );

    if (num_blocks > 1) {
        auto block_prefix = torch::empty({num_blocks}, fopts);
        recursive_scan_sids(
            block_totals.data_ptr<float>(),
            block_sids.data_ptr<int64_t>(),
            block_prefix.data_ptr<float>(),
            num_blocks,
            stream,
            fopts,
            iopts
        );
        seg_add_carry_sids_kernel<<<static_cast<unsigned int>(num_blocks), BLOCK_SIZE, 0, stream>>>(
            out_vals, seg_ids,
            block_prefix.data_ptr<float>(),
            block_sids.data_ptr<int64_t>(),
            M
        );
    }
}

}  // namespace

torch::Tensor launch_seg_scan(torch::Tensor values, torch::Tensor offsets) {
    TORCH_CHECK(values.is_cuda() && offsets.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(values.dtype() == torch::kFloat32, "values must be float32");
    TORCH_CHECK(offsets.dtype() == torch::kInt64, "offsets must be int64");
    TORCH_CHECK(values.dim() == 1 && offsets.dim() == 1, "Inputs must be 1D tensors");

    int64_t N = values.numel();
    auto out = torch::empty({N}, values.options());
    int64_t S = offsets.numel() - 1;
    if (N == 0 || S <= 0) {
        return out;
    }

    auto o_c = offsets.contiguous();
    auto stream = c10::cuda::getCurrentCUDAStream(values.device().index());
    auto fopts = values.options();
    auto iopts = o_c.options();

    int64_t num_blocks = (N + TILE_SIZE - 1) / TILE_SIZE;
    auto block_totals = torch::empty({num_blocks}, fopts);
    auto block_sids = torch::empty({num_blocks}, iopts);

    seg_tile_scan_offsets_kernel<<<static_cast<unsigned int>(num_blocks), BLOCK_SIZE, 0, stream>>>(
        values.data_ptr<float>(),
        o_c.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        block_totals.data_ptr<float>(),
        block_sids.data_ptr<int64_t>(),
        N,
        S,
        values.stride(0)
    );

    if (num_blocks > 1) {
        auto block_prefix = torch::empty({num_blocks}, fopts);
        recursive_scan_sids(
            block_totals.data_ptr<float>(),
            block_sids.data_ptr<int64_t>(),
            block_prefix.data_ptr<float>(),
            num_blocks,
            stream,
            fopts,
            iopts
        );
        seg_add_carry_offsets_kernel<<<static_cast<unsigned int>(num_blocks), BLOCK_SIZE, 0, stream>>>(
            out.data_ptr<float>(),
            o_c.data_ptr<int64_t>(),
            block_prefix.data_ptr<float>(),
            block_sids.data_ptr<int64_t>(),
            N
        );
    }

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_seg_scan", &launch_seg_scan, "Warp-Shuffle Segmented Inclusive Prefix Scan");
}
EOF

cat <<'EOF' > /workspace/submission/kernel.py
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

_EXT = None


def _get_ext():
    global _EXT
    if _EXT is None:
        build_dir = os.path.join(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp"), "t3_segmented_prefix_scan_ext")
        os.makedirs(build_dir, exist_ok=True)
        cu_path = Path(__file__).resolve().parent / "scan_kernel.cu"
        _EXT = load(
            name="t3_segmented_prefix_scan_ext",
            sources=[str(cu_path)],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


def run(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    return _get_ext().launch_seg_scan(values, offsets)
EOF
