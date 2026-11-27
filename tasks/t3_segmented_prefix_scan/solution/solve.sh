#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/scan_kernel.cu
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <vector>

constexpr int BLOCK_SIZE = 256;

__global__ void assign_seg_ids_kernel(
    const int64_t* __restrict__ offsets,
    int64_t* __restrict__ seg_ids,
    int64_t N,
    int64_t S
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) return;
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
    seg_ids[idx] = lo - 1;
}

__global__ void seg_block_scan_kernel(
    const float* __restrict__ in_vals,
    const int64_t* __restrict__ seg_ids,
    float* __restrict__ out_vals,
    float* __restrict__ block_totals,
    int64_t* __restrict__ block_sids,
    int64_t N
) {
    __shared__ float s_val[BLOCK_SIZE];
    __shared__ int s_flag[BLOCK_SIZE];

    int tid = threadIdx.x;
    int64_t block_start = static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE;
    int64_t idx = block_start + tid;

    float v = 0.0f;
    int64_t sid = -1;
    if (idx < N) {
        v = in_vals[idx];
        sid = seg_ids[idx];
    }
    int flag = 0;
    if (tid == 0) {
        flag = 1;
    } else if (idx < N && sid != seg_ids[idx - 1]) {
        flag = 1;
    }
    s_val[tid] = v;
    s_flag[tid] = flag;
    __syncthreads();

    for (int offset = 1; offset < BLOCK_SIZE; offset <<= 1) {
        float add_v = 0.0f;
        int add_f = 0;
        if (tid >= offset && s_flag[tid] == 0) {
            add_v = s_val[tid - offset];
            add_f = s_flag[tid - offset];
        }
        __syncthreads();
        if (tid >= offset && s_flag[tid] == 0) {
            s_val[tid] += add_v;
            s_flag[tid] |= add_f;
        }
        __syncthreads();
    }

    if (idx < N) {
        out_vals[idx] = s_val[tid];
    }

    int last_tid = static_cast<int>(min(static_cast<int64_t>(BLOCK_SIZE - 1), N - 1 - block_start));
    if (tid == last_tid) {
        block_totals[blockIdx.x] = s_val[last_tid];
        block_sids[blockIdx.x] = sid;
    }
}

__global__ void seg_add_carry_kernel(
    float* __restrict__ out_vals,
    const int64_t* __restrict__ seg_ids,
    const float* __restrict__ block_prefix,
    const int64_t* __restrict__ block_sids,
    int64_t N
) {
    if (blockIdx.x == 0) return;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * BLOCK_SIZE + threadIdx.x;
    if (idx >= N) return;
    int64_t carry_sid = block_sids[blockIdx.x - 1];
    if (seg_ids[idx] == carry_sid) {
        out_vals[idx] += block_prefix[blockIdx.x - 1];
    }
}

static void recursive_seg_scan(
    const float* in_vals,
    const int64_t* seg_ids,
    float* out_vals,
    int64_t N,
    c10::cuda::CUDAStream stream,
    const c10::TensorOptions& fopts,
    const c10::TensorOptions& iopts
) {
    if (N <= 0) return;
    int64_t num_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    auto block_totals = torch::empty({num_blocks}, fopts);
    auto block_sids = torch::empty({num_blocks}, iopts);

    seg_block_scan_kernel<<<static_cast<unsigned int>(num_blocks), BLOCK_SIZE, 0, stream>>>(
        in_vals,
        seg_ids,
        out_vals,
        block_totals.data_ptr<float>(),
        block_sids.data_ptr<int64_t>(),
        N
    );

    if (num_blocks > 1) {
        auto block_prefix = torch::empty({num_blocks}, fopts);
        recursive_seg_scan(
            block_totals.data_ptr<float>(),
            block_sids.data_ptr<int64_t>(),
            block_prefix.data_ptr<float>(),
            num_blocks,
            stream,
            fopts,
            iopts
        );
        seg_add_carry_kernel<<<static_cast<unsigned int>(num_blocks), BLOCK_SIZE, 0, stream>>>(
            out_vals,
            seg_ids,
            block_prefix.data_ptr<float>(),
            block_sids.data_ptr<int64_t>(),
            N
        );
    }
}

torch::Tensor launch_seg_scan(torch::Tensor values, torch::Tensor offsets) {
    TORCH_CHECK(values.is_cuda() && offsets.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(values.dtype() == torch::kFloat32, "values must be float32");
    TORCH_CHECK(offsets.dtype() == torch::kInt64, "offsets must be int64");

    auto v_c = values.contiguous();
    auto o_c = offsets.contiguous();
    int64_t N = v_c.numel();
    int64_t S = o_c.numel() - 1;
    auto out = torch::empty_like(v_c);
    if (N == 0 || S <= 0) {
        return out;
    }

    auto stream = c10::cuda::getCurrentCUDAStream(v_c.device().index());
    auto iopts = o_c.options();
    auto fopts = v_c.options();
    auto seg_ids = torch::empty({N}, iopts);

    int64_t grid_assign = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    assign_seg_ids_kernel<<<static_cast<unsigned int>(grid_assign), BLOCK_SIZE, 0, stream>>>(
        o_c.data_ptr<int64_t>(),
        seg_ids.data_ptr<int64_t>(),
        N,
        S
    );

    recursive_seg_scan(
        v_c.data_ptr<float>(),
        seg_ids.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        N,
        stream,
        fopts,
        iopts
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_seg_scan", &launch_seg_scan, "Segmented Inclusive Prefix Scan");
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
        build_dir = "/tmp/t3_segmented_prefix_scan_ext"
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
