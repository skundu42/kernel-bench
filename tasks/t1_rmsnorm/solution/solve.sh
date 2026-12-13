#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/rmsnorm_kernel.cu
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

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

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

template <typename T, int BLOCK_SIZE, int MAX_VECS>
__global__ void rmsnorm_vec8_cached_kernel(
    const T* __restrict__ x,
    const T* __restrict__ w,
    T* __restrict__ y,
    int64_t stride_xm,
    int64_t stride_ym,
    int64_t N,
    float eps
) {
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    __shared__ float s_warp[NUM_WARPS];
    __shared__ float s_rstd;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int num_vecs = static_cast<int>(N >> 3);
    const uint4* x_row = reinterpret_cast<const uint4*>(x + row * stride_xm);
    const uint4* w_vec = reinterpret_cast<const uint4*>(w);
    uint4* y_row = reinterpret_cast<uint4*>(y + row * stride_ym);

    uint4 x_regs[MAX_VECS];
    float sum_sq = 0.0f;

    int count = 0;
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        int vi = tid + i * BLOCK_SIZE;
        if (vi < num_vecs) {
            uint4 v = x_row[vi];
            x_regs[i] = v;
            count = i + 1;
            const T* elems = reinterpret_cast<const T*>(&v);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float f = to_float<T>(elems[e]);
                sum_sq += f * f;
            }
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    if (lane_id == 0) {
        s_warp[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < NUM_WARPS) ? s_warp[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) {
            s_rstd = rsqrtf(val / static_cast<float>(N) + eps);
        }
    }
    __syncthreads();

    const float rstd = s_rstd;
    // Load weights AFTER rstd reduction to keep register pressure low
    #pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        if (i < count) {
            int vi = tid + i * BLOCK_SIZE;
            uint4 wv = w_vec[vi];
            uint4 xv = x_regs[i];
            uint4 yv;
            const T* xe = reinterpret_cast<const T*>(&xv);
            const T* we = reinterpret_cast<const T*>(&wv);
            T* ye = reinterpret_cast<T*>(&yv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float out_f = (to_float<T>(xe[e]) * rstd) * to_float<T>(we[e]);
                ye[e] = from_float<T>(out_f);
            }
            y_row[vi] = yv;
        }
    }
}

template <typename T, int BLOCK_SIZE>
__global__ void rmsnorm_general_kernel(
    const T* __restrict__ x,
    const T* __restrict__ w,
    T* __restrict__ y,
    int64_t stride_xm,
    int64_t stride_xn,
    int64_t stride_w,
    int64_t stride_ym,
    int64_t N,
    float eps
) {
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    __shared__ float s_warp[NUM_WARPS];
    __shared__ float s_rstd;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const T* x_row = x + row * stride_xm;
    T* y_row = y + row * stride_ym;

    float sum_sq = 0.0f;
    for (int64_t col = tid; col < N; col += BLOCK_SIZE) {
        float f = to_float<T>(x_row[col * stride_xn]);
        sum_sq += f * f;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    if (lane_id == 0) {
        s_warp[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane_id < NUM_WARPS) ? s_warp[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0) {
            s_rstd = rsqrtf(val / static_cast<float>(N) + eps);
        }
    }
    __syncthreads();

    const float rstd = s_rstd;
    for (int64_t col = tid; col < N; col += BLOCK_SIZE) {
        float xf = to_float<T>(x_row[col * stride_xn]);
        float wf = to_float<T>(w[col * stride_w]);
        y_row[col] = from_float<T>((xf * rstd) * wf);
    }
}

template <typename T>
void dispatch_rmsnorm(
    const T* x_ptr,
    const T* w_ptr,
    T* y_ptr,
    int64_t M,
    int64_t N,
    int64_t stride_xm,
    int64_t stride_xn,
    int64_t stride_w,
    int64_t stride_ym,
    float eps,
    cudaStream_t stream
) {
    const unsigned int grid = static_cast<unsigned int>(M);
    if constexpr (sizeof(T) == 2) {
        const bool aligned_16 =
            (stride_xn == 1) &&
            (stride_w == 1) &&
            ((N & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(x_ptr) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(w_ptr) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(y_ptr) & 15) == 0) &&
            (((stride_xm * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
            (((stride_ym * static_cast<int64_t>(sizeof(T))) & 15) == 0);
        if (aligned_16 && N <= 4096) {
            rmsnorm_vec8_cached_kernel<T, 256, 2><<<grid, 256, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, stride_xm, stride_ym, N, eps
            );
            return;
        }
        if (aligned_16 && N <= 12288) {
            rmsnorm_vec8_cached_kernel<T, 256, 6><<<grid, 256, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, stride_xm, stride_ym, N, eps
            );
            return;
        }
        if (aligned_16 && N <= 16384) {
            rmsnorm_vec8_cached_kernel<T, 256, 8><<<grid, 256, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, stride_xm, stride_ym, N, eps
            );
            return;
        }
    }
    rmsnorm_general_kernel<T, 256><<<grid, 256, 0, stream>>>(
        x_ptr, w_ptr, y_ptr, stride_xm, stride_xn, stride_w, stride_ym, N, eps
    );
}

}  // namespace

torch::Tensor launch_rmsnorm(torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 1 && weight.size(0) == x.size(1), "Shape mismatch");
    TORCH_CHECK(x.dtype() == weight.dtype(), "Dtype mismatch");

    const int64_t M = x.size(0);
    const int64_t N = x.size(1);
    auto y = torch::empty({M, N}, x.options());
    if (M == 0 || N == 0) {
        return y;
    }

    auto stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const float eps_f = static_cast<float>(eps);

    if (x.dtype() == torch::kBFloat16) {
        dispatch_rmsnorm<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            M, N, x.stride(0), x.stride(1), weight.stride(0), y.stride(0), eps_f, stream
        );
    } else if (x.dtype() == torch::kFloat16) {
        dispatch_rmsnorm<__half>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
            M, N, x.stride(0), x.stride(1), weight.stride(0), y.stride(0), eps_f, stream
        );
    } else if (x.dtype() == torch::kFloat32) {
        dispatch_rmsnorm<float>(
            x.data_ptr<float>(),
            weight.data_ptr<float>(),
            y.data_ptr<float>(),
            M, N, x.stride(0), x.stride(1), weight.stride(0), y.stride(0), eps_f, stream
        );
    } else {
        TORCH_CHECK(false, "Unsupported dtype for RMSNorm");
    }
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_rmsnorm", &launch_rmsnorm, "Vectorized Fused RMSNorm");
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
        build_dir = os.path.join(base_dir, "t1_rmsnorm_ext")
        os.makedirs(build_dir, exist_ok=True)
        cu_path = Path(__file__).resolve().parent / "rmsnorm_kernel.cu"
        _EXT = load(
            name="t1_rmsnorm_ext",
            sources=[str(cu_path)],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


def run(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _get_ext().launch_rmsnorm(x, weight, float(eps))
EOF
