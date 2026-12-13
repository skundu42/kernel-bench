#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/topk_kernel.cu
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int BLOCK_SIZE = 256;
constexpr int BUF_SIZE = 512;

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

__device__ __forceinline__ bool is_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    if (va != vb) return va > vb;
    return ia < ib;
}

// 512-element parallel bitonic sort in shared memory using 256 threads (descending by value, ascending by idx)
__device__ __forceinline__ void block_bitonic_sort_512(float* s_val, int32_t* s_idx) {
    const int tid = threadIdx.x;
    for (int k = 2; k <= BUF_SIZE; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int pos = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int partner = pos ^ j;
            const bool asc = ((pos & k) != 0);
            const float va = s_val[pos];
            const int32_t ia = s_idx[pos];
            const float vb = s_val[partner];
            const int32_t ib = s_idx[partner];
            const bool do_swap = asc ? is_better(va, ia, vb, ib) : is_better(vb, ib, va, ia);
            if (do_swap) {
                s_val[pos] = vb;
                s_idx[pos] = ib;
                s_val[partner] = va;
                s_idx[partner] = ia;
            }
            __syncthreads();
        }
    }
}

// Fast dedicated K==1 warp-shuffle argmax kernels
template <typename T>
__global__ void topk_k1_stage1_kernel(
    const T* __restrict__ logits,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    T* __restrict__ direct_val,
    int64_t* __restrict__ direct_idx,
    int64_t stride_b,
    int64_t stride_v,
    int64_t V,
    int64_t chunk_size,
    int splits
) {
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    __shared__ float s_wval[NUM_WARPS];
    __shared__ int32_t s_widx[NUM_WARPS];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int64_t start_col = static_cast<int64_t>(split_id) * chunk_size;
    const int64_t end_col = min(start_col + chunk_size, V);
    const T* row_ptr = logits + row * stride_b;

    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (int64_t col = start_col + tid; col < end_col; col += BLOCK_SIZE) {
        float v = to_float<T>(row_ptr[col * stride_v]);
        int32_t ci = static_cast<int32_t>(col);
        if (is_better(v, ci, best_v, best_i)) {
            best_v = v;
            best_i = ci;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, offset);
        int32_t oi = __shfl_down_sync(0xffffffff, best_i, offset);
        if (is_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane_id == 0) {
        s_wval[warp_id] = best_v;
        s_widx[warp_id] = best_i;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < NUM_WARPS) ? s_wval[lane_id] : -INFINITY;
        int32_t ci = (lane_id < NUM_WARPS) ? s_widx[lane_id] : -1;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, offset);
            int32_t oi = __shfl_down_sync(0xffffffff, ci, offset);
            if (is_better(ov, oi, v, ci)) {
                v = ov;
                ci = oi;
            }
        }
        if (lane_id == 0) {
            if (splits == 1) {
                direct_val[row] = from_float<T>(v);
                direct_idx[row] = static_cast<int64_t>(ci);
            } else {
                part_val[row * splits + split_id] = v;
                part_idx[row * splits + split_id] = ci;
            }
        }
    }
}

template <typename T>
__global__ void topk_k1_stage2_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    T* __restrict__ out_val,
    int64_t* __restrict__ out_idx,
    int splits
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int lane_id = threadIdx.x;
    float v = (lane_id < splits) ? part_val[row * splits + lane_id] : -INFINITY;
    int32_t ci = (lane_id < splits) ? part_idx[row * splits + lane_id] : -1;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, v, offset);
        int32_t oi = __shfl_down_sync(0xffffffff, ci, offset);
        if (is_better(ov, oi, v, ci)) {
            v = ov;
            ci = oi;
        }
    }
    if (lane_id == 0) {
        out_val[row] = from_float<T>(v);
        out_idx[row] = static_cast<int64_t>(ci);
    }
}

// General buffered threshold-pruned block bitonic Top-K (1 <= K <= 64)
template <typename T>
__global__ void topk_stage1_kernel(
    const T* __restrict__ logits,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    T* __restrict__ direct_val,
    int64_t* __restrict__ direct_idx,
    int64_t stride_b,
    int64_t stride_v,
    int64_t V,
    int64_t chunk_size,
    int K,
    int splits
) {
    __shared__ float s_val[BUF_SIZE];
    __shared__ int32_t s_idx[BUF_SIZE];
    __shared__ int s_count;
    __shared__ int s_filled;
    __shared__ float s_threshold;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int split_id = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;

    // Initialize entire shared buffer cleanly (zero uninitialized reads)
    s_val[tid] = -INFINITY;
    s_val[tid + BLOCK_SIZE] = -INFINITY;
    s_idx[tid] = -1;
    s_idx[tid + BLOCK_SIZE] = -1;
    if (tid == 0) {
        s_count = 0;
        s_filled = 0;
        s_threshold = -INFINITY;
    }
    __syncthreads();

    const int64_t start_col = static_cast<int64_t>(split_id) * chunk_size;
    const int64_t end_col = min(start_col + chunk_size, V);
    const T* row_ptr = logits + row * stride_b;

    for (int64_t base = start_col; base < end_col; base += BLOCK_SIZE) {
        const int64_t col = base + tid;
        const bool valid = (col < end_col);
        const float v = valid ? to_float<T>(row_ptr[col * stride_v]) : -INFINITY;

        const int cur_filled = s_filled;
        const float cur_thresh = s_threshold;
        const bool pass = valid && ((cur_filled < K) || (v > cur_thresh));
        const int n_pass = __syncthreads_count(pass);

        if (n_pass > 0) {
            const int cur_count = s_count;
            if (cur_count + n_pass > BUF_SIZE) {
                block_bitonic_sort_512(s_val, s_idx);
                if (tid >= K) {
                    s_val[tid] = -INFINITY;
                    s_idx[tid] = -1;
                }
                s_val[tid + BLOCK_SIZE] = -INFINITY;
                s_idx[tid + BLOCK_SIZE] = -1;
                if (tid == 0) {
                    int kept = (cur_count < K) ? cur_count : K;
                    s_filled = kept;
                    s_count = kept;
                    s_threshold = (kept == K) ? s_val[K - 1] : -INFINITY;
                }
                __syncthreads();
            } else {
                __syncthreads();
            }

            if (pass) {
                int dst = atomicAdd(&s_count, 1);
                s_val[dst] = v;
                s_idx[dst] = static_cast<int32_t>(col);
            }
            __syncthreads();

            const int new_count = s_count;
            if (cur_filled < K && new_count >= K) {
                block_bitonic_sort_512(s_val, s_idx);
                if (tid >= K) {
                    s_val[tid] = -INFINITY;
                    s_idx[tid] = -1;
                }
                s_val[tid + BLOCK_SIZE] = -INFINITY;
                s_idx[tid + BLOCK_SIZE] = -1;
                if (tid == 0) {
                    s_filled = K;
                    s_count = K;
                    s_threshold = s_val[K - 1];
                }
                __syncthreads();
            }
        }
    }

    // Final exact sort of buffered candidates
    block_bitonic_sort_512(s_val, s_idx);

    if (tid < K) {
        if (splits == 1) {
            direct_val[row * K + tid] = from_float<T>(s_val[tid]);
            direct_idx[row * K + tid] = static_cast<int64_t>(s_idx[tid]);
        } else {
            const int64_t out_off = (row * splits + split_id) * K + tid;
            part_val[out_off] = s_val[tid];
            part_idx[out_off] = s_idx[tid];
        }
    }
}

template <typename T>
__global__ void topk_stage2_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    T* __restrict__ out_val,
    int64_t* __restrict__ out_idx,
    int total_cands,
    int K
) {
    __shared__ float s_val[BUF_SIZE];
    __shared__ int32_t s_idx[BUF_SIZE];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int64_t row_off = row * total_cands;

    if (tid < total_cands) {
        s_val[tid] = part_val[row_off + tid];
        s_idx[tid] = part_idx[row_off + tid];
    } else {
        s_val[tid] = -INFINITY;
        s_idx[tid] = -1;
    }
    const int tid2 = tid + BLOCK_SIZE;
    if (tid2 < total_cands) {
        s_val[tid2] = part_val[row_off + tid2];
        s_idx[tid2] = part_idx[row_off + tid2];
    } else {
        s_val[tid2] = -INFINITY;
        s_idx[tid2] = -1;
    }
    __syncthreads();

    block_bitonic_sort_512(s_val, s_idx);

    if (tid < K) {
        out_val[row * K + tid] = from_float<T>(s_val[tid]);
        out_idx[row * K + tid] = static_cast<int64_t>(s_idx[tid]);
    }
}

template <typename T>
void dispatch_topk(
    const T* logits_ptr,
    T* out_val_ptr,
    int64_t* out_idx_ptr,
    int64_t B,
    int64_t V,
    int64_t stride_b,
    int64_t stride_v,
    int K,
    const c10::TensorOptions& fopts,
    const c10::TensorOptions& i32opts,
    cudaStream_t stream
) {
    if (K == 1) {
        int splits = 1;
        if (V > 2048) {
            int max_s = static_cast<int>((V + 1023) / 1024);
            splits = (max_s < 32) ? max_s : 32;
        }
        int64_t chunk_size = ((V + splits - 1) / splits + 15) & ~int64_t(15);
        if (chunk_size < 1) chunk_size = 1;
        splits = static_cast<int>((V + chunk_size - 1) / chunk_size);

        if (splits == 1) {
            dim3 grid(static_cast<unsigned int>(B), 1);
            topk_k1_stage1_kernel<T><<<grid, BLOCK_SIZE, 0, stream>>>(
                logits_ptr, nullptr, nullptr, out_val_ptr, out_idx_ptr,
                stride_b, stride_v, V, chunk_size, 1
            );
        } else {
            auto part_val = torch::empty({B, splits}, fopts);
            auto part_idx = torch::empty({B, splits}, i32opts);
            dim3 grid1(static_cast<unsigned int>(B), static_cast<unsigned int>(splits));
            topk_k1_stage1_kernel<T><<<grid1, BLOCK_SIZE, 0, stream>>>(
                logits_ptr, part_val.data_ptr<float>(), part_idx.data_ptr<int32_t>(),
                nullptr, nullptr, stride_b, stride_v, V, chunk_size, splits
            );
            topk_k1_stage2_kernel<T><<<static_cast<unsigned int>(B), 32, 0, stream>>>(
                part_val.data_ptr<float>(), part_idx.data_ptr<int32_t>(),
                out_val_ptr, out_idx_ptr, splits
            );
        }
        return;
    }

    int splits = 1;
    if (V > 2048) {
        int cap_by_buf = BUF_SIZE / K;
        int cap_by_v = static_cast<int>((V + 1023) / 1024);
        splits = 16;
        if (cap_by_buf < splits) splits = cap_by_buf;
        if (cap_by_v < splits) splits = cap_by_v;
        if (splits < 1) splits = 1;
    }
    int64_t chunk_size = ((V + splits - 1) / splits + 15) & ~int64_t(15);
    if (chunk_size < 1) chunk_size = 1;
    splits = static_cast<int>((V + chunk_size - 1) / chunk_size);

    if (splits == 1) {
        dim3 grid(static_cast<unsigned int>(B), 1);
        topk_stage1_kernel<T><<<grid, BLOCK_SIZE, 0, stream>>>(
            logits_ptr, nullptr, nullptr, out_val_ptr, out_idx_ptr,
            stride_b, stride_v, V, chunk_size, K, 1
        );
    } else {
        const int total_cands = splits * K;
        auto part_val = torch::empty({B, total_cands}, fopts);
        auto part_idx = torch::empty({B, total_cands}, i32opts);
        dim3 grid1(static_cast<unsigned int>(B), static_cast<unsigned int>(splits));
        topk_stage1_kernel<T><<<grid1, BLOCK_SIZE, 0, stream>>>(
            logits_ptr, part_val.data_ptr<float>(), part_idx.data_ptr<int32_t>(),
            nullptr, nullptr, stride_b, stride_v, V, chunk_size, K, splits
        );
        topk_stage2_kernel<T><<<static_cast<unsigned int>(B), BLOCK_SIZE, 0, stream>>>(
            part_val.data_ptr<float>(), part_idx.data_ptr<int32_t>(),
            out_val_ptr, out_idx_ptr, total_cands, K
        );
    }
}

}  // namespace

std::vector<torch::Tensor> launch_batched_topk(torch::Tensor logits, int64_t k) {
    TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
    TORCH_CHECK(logits.dim() == 2, "logits must be 2D (B, V)");
    const int64_t B = logits.size(0);
    const int64_t V = logits.size(1);
    TORCH_CHECK(k >= 1 && k <= 64 && k <= V, "k must satisfy 1 <= k <= min(64, V)");

    auto out_val = torch::empty({B, k}, logits.options());
    auto out_idx = torch::empty({B, k}, logits.options().dtype(torch::kInt64));
    if (B == 0) {
        return {out_val, out_idx};
    }

    auto stream = c10::cuda::getCurrentCUDAStream(logits.device().index()).stream();
    auto fopts = logits.options().dtype(torch::kFloat32);
    auto i32opts = logits.options().dtype(torch::kInt32);
    const int K = static_cast<int>(k);

    if (logits.dtype() == torch::kBFloat16) {
        dispatch_topk<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out_val.data_ptr<at::BFloat16>()),
            out_idx.data_ptr<int64_t>(),
            B, V, logits.stride(0), logits.stride(1), K, fopts, i32opts, stream
        );
    } else if (logits.dtype() == torch::kFloat16) {
        dispatch_topk<__half>(
            reinterpret_cast<const __half*>(logits.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out_val.data_ptr<at::Half>()),
            out_idx.data_ptr<int64_t>(),
            B, V, logits.stride(0), logits.stride(1), K, fopts, i32opts, stream
        );
    } else if (logits.dtype() == torch::kFloat32) {
        dispatch_topk<float>(
            logits.data_ptr<float>(),
            out_val.data_ptr<float>(),
            out_idx.data_ptr<int64_t>(),
            B, V, logits.stride(0), logits.stride(1), K, fopts, i32opts, stream
        );
    } else {
        TORCH_CHECK(false, "Unsupported dtype for batched Top-K");
    }
    return {out_val, out_idx};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_batched_topk", &launch_batched_topk, "Batched Row-Wise Vocabulary Top-K");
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
        base_dir = os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp")
        build_dir = os.path.join(base_dir, "t2_batched_topk_vocab_ext")
        os.makedirs(build_dir, exist_ok=True)
        cu_path = Path(__file__).resolve().parent / "topk_kernel.cu"
        _EXT = load(
            name="t2_batched_topk_vocab_ext",
            sources=[str(cu_path)],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


def run(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    res = _get_ext().launch_batched_topk(logits, int(k))
    return res[0], res[1]
EOF
