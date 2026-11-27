#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/gemm_kernel.cu
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;

__global__ void wmma_tiled_gemm_fp16_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M,
    int N,
    int K
) {
    __shared__ union {
        struct {
            __half As[BM][BK + 8];
            __half Bs[BK][BN + 8];
        } ab;
        float Cs[BM][BN];
    } smem;

    int block_m = blockIdx.y * BM;
    int block_n = blockIdx.x * BN;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int warp_m = warp_id >> 1;   // 0..3 (each 16 rows)
    int warp_n = warp_id & 1;    // 0..1 (each 32 cols -> 2 x 16 tiles)

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load BM x BK = 1024 halfs with 256 threads (4 elements per thread)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int lm = idx / BK;
            int lk = idx % BK;
            int gm = block_m + lm;
            int gk = k0 + lk;
            smem.ab.As[lm][lk] = (gm < M && gk < K) ? A[gm * K + gk] : __float2half(0.0f);
        }
        // Load BK x BN = 1024 halfs with 256 threads (4 elements per thread)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int lk = idx / BN;
            int ln = idx % BN;
            int gk = k0 + lk;
            int gn = block_n + ln;
            smem.ab.Bs[lk][ln] = (gk < K && gn < N) ? B[gk * N + gn] : __float2half(0.0f);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::load_matrix_sync(a_frag, &smem.ab.As[warp_m * 16][0], BK + 8);

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
            wmma::load_matrix_sync(b_frag, &smem.ab.Bs[0][warp_n * 32 + j * 16], BN + 8);
            wmma::mma_sync(acc[j], a_frag, b_frag, acc[j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(
            &smem.Cs[warp_m * 16][warp_n * 32 + j * 16],
            acc[j],
            BN,
            wmma::mem_row_major
        );
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = tid + i * 256;
        int lm = idx / BN;
        int ln = idx % BN;
        int gm = block_m + lm;
        int gn = block_n + ln;
        if (gm < M && gn < N) {
            C[gm * N + gn] = __float2half(smem.Cs[lm][ln]);
        }
    }
}

torch::Tensor launch_gemm_fp16(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.dtype() == torch::kFloat16 && b.dtype() == torch::kFloat16, "Inputs must be float16");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "Shape mismatch");

    auto a_c = a.contiguous();
    auto b_c = b.contiguous();
    int M = static_cast<int>(a_c.size(0));
    int K = static_cast<int>(a_c.size(1));
    int N = static_cast<int>(b_c.size(1));

    auto c = torch::empty({M, N}, a_c.options());
    dim3 block(256);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    auto stream = c10::cuda::getCurrentCUDAStream(a_c.device().index());
    wmma_tiled_gemm_fp16_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __half*>(a_c.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(b_c.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(c.data_ptr<at::Half>()),
        M,
        N,
        K
    );
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_gemm_fp16", &launch_gemm_fp16, "WMMA Tiled FP16 GEMM");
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
        build_dir = "/tmp/t3_tiled_gemm_fp16_ext"
        os.makedirs(build_dir, exist_ok=True)
        cu_path = Path(__file__).resolve().parent / "gemm_kernel.cu"
        _EXT = load(
            name="t3_tiled_gemm_fp16_ext",
            sources=[str(cu_path)],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


def run(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _get_ext().launch_gemm_fp16(a, b)
EOF
