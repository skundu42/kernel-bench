#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/w4a16_kernel.cu
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cstdint>

constexpr int SPLIT_K = 8;
constexpr int DECODE_THREADS = 128;

__global__ void w4a16_decode_splitk_kernel(
    const __half* __restrict__ X,
    const int32_t* __restrict__ W_packed,
    const __half* __restrict__ Scales,
    const __half* __restrict__ Zeros,
    float* __restrict__ Partial,
    int M,
    int K,
    int N,
    int group_size
) {
    int n = blockIdx.x * DECODE_THREADS + threadIdx.x;
    int split = blockIdx.y;
    if (n >= N) return;

    int kp_total = K >> 3;
    int kp_per_split = (kp_total + SPLIT_K - 1) / SPLIT_K;
    int kp_start = split * kp_per_split;
    int kp_end = min(kp_total, kp_start + kp_per_split);

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int kp = kp_start; kp < kp_end; ++kp) {
        int k_base = kp << 3;
        int g = k_base / group_size;
        float sc = __half2float(Scales[g * N + n]);
        float zp = __half2float(Zeros[g * N + n]);
        int32_t packed = W_packed[kp * N + n];

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = (packed >> (i * 4)) & 0xF;
            float w = (static_cast<float>(q) - zp) * sc;
            int k = k_base + i;
            for (int m = 0; m < M; ++m) {
                acc[m] += __half2float(X[m * K + k]) * w;
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        Partial[(split * M + m) * N + n] = acc[m];
    }
}

__global__ void w4a16_reduce_splitk_kernel(
    const float* __restrict__ Partial,
    __half* __restrict__ Y,
    int M,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        sum += Partial[s * total + idx];
    }
    Y[idx] = __float2half(sum);
}

constexpr int BM = 32;
constexpr int BN = 32;
constexpr int BK = 32;

__global__ void w4a16_prefill_tiled_kernel(
    const __half* __restrict__ X,
    const int32_t* __restrict__ W_packed,
    const __half* __restrict__ Scales,
    const __half* __restrict__ Zeros,
    __half* __restrict__ Y,
    int M,
    int K,
    int N,
    int group_size
) {
    __shared__ float Xs[BM][BK + 1];
    __shared__ float Ws[BK][BN + 1];

    int block_m = blockIdx.y * BM;
    int block_n = blockIdx.x * BN;
    int tx = threadIdx.x;  // 0..15
    int ty = threadIdx.y;  // 0..15
    int tid = ty * 16 + tx;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int lm = idx >> 5;
            int lk = idx & 31;
            int gm = block_m + lm;
            int gk = k0 + lk;
            Xs[lm][lk] = (gm < M && gk < K) ? __half2float(X[gm * K + gk]) : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int lk = idx >> 5;
            int ln = idx & 31;
            int gk = k0 + lk;
            int gn = block_n + ln;
            float val = 0.0f;
            if (gk < K && gn < N) {
                int32_t packed = W_packed[(gk >> 3) * N + gn];
                int q = (packed >> ((gk & 7) * 4)) & 0xF;
                int g = gk / group_size;
                float sc = __half2float(Scales[g * N + gn]);
                float zp = __half2float(Zeros[g * N + gn]);
                val = (static_cast<float>(q) - zp) * sc;
            }
            Ws[lk][ln] = val;
        }
        __syncthreads();

        int r0 = ty * 2;
        int c0 = tx * 2;
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float x0 = Xs[r0][kk];
            float x1 = Xs[r0 + 1][kk];
            float w0 = Ws[kk][c0];
            float w1 = Ws[kk][c0 + 1];
            acc00 += x0 * w0;
            acc01 += x0 * w1;
            acc10 += x1 * w0;
            acc11 += x1 * w1;
        }
        __syncthreads();
    }

    int gm0 = block_m + ty * 2;
    int gn0 = block_n + tx * 2;
    if (gm0 < M && gn0 < N) Y[gm0 * N + gn0] = __float2half(acc00);
    if (gm0 < M && (gn0 + 1) < N) Y[gm0 * N + (gn0 + 1)] = __float2half(acc01);
    if ((gm0 + 1) < M && gn0 < N) Y[(gm0 + 1) * N + gn0] = __float2half(acc10);
    if ((gm0 + 1) < M && (gn0 + 1) < N) Y[(gm0 + 1) * N + (gn0 + 1)] = __float2half(acc11);
}

torch::Tensor launch_w4a16_gemm(
    torch::Tensor x,
    torch::Tensor w_packed,
    torch::Tensor scales,
    torch::Tensor zeros,
    int64_t group_size
) {
    TORCH_CHECK(x.is_cuda() && w_packed.is_cuda(), "Inputs must be CUDA tensors");
    auto x_c = x.contiguous();
    auto wp_c = w_packed.contiguous();
    auto sc_c = scales.contiguous();
    auto zp_c = zeros.contiguous();

    int M = static_cast<int>(x_c.size(0));
    int K = static_cast<int>(x_c.size(1));
    int N = static_cast<int>(wp_c.size(1));
    int gs = static_cast<int>(group_size);

    auto y = torch::empty({M, N}, x_c.options());
    auto stream = c10::cuda::getCurrentCUDAStream(x_c.device().index());

    if (M <= 8) {
        auto partial = torch::empty({SPLIT_K, M, N}, x_c.options().dtype(torch::kFloat32));
        dim3 block(DECODE_THREADS);
        dim3 grid((N + DECODE_THREADS - 1) / DECODE_THREADS, SPLIT_K);
        w4a16_decode_splitk_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
            wp_c.data_ptr<int32_t>(),
            reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(zp_c.data_ptr<at::Half>()),
            partial.data_ptr<float>(),
            M, K, N, gs
        );
        int total = M * N;
        w4a16_reduce_splitk_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            partial.data_ptr<float>(),
            reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
            M, N
        );
        return y;
    }

    dim3 block(16, 16);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    w4a16_prefill_tiled_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(x_c.data_ptr<at::Half>()),
        wp_c.data_ptr<int32_t>(),
        reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(zp_c.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
        M, K, N, gs
    );
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_w4a16_gemm", &launch_w4a16_gemm, "W4A16 Weight-Only INT4 GEMM");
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
        build_dir = "/tmp/t4_w4a16_gemm_ext"
        os.makedirs(build_dir, exist_ok=True)
        cu_path = Path(__file__).resolve().parent / "w4a16_kernel.cu"
        _EXT = load(
            name="t4_w4a16_gemm_ext",
            sources=[str(cu_path)],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


def run(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    return _get_ext().launch_w4a16_gemm(x, w_packed, scales, zeros, int(group_size))
EOF
