#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/gemm_kernel.cu
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 32;
constexpr int STAGES = 3;

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t dst_smem, const void* src_global) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(dst_smem), "l"(src_global)
    );
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

template <bool ALIGNED>
__device__ __forceinline__ void load_ab_stage(
    __half (*As_stage)[BK],
    __half (*Bs_stage)[BN],
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    int M, int N, int K,
    int block_m, int block_n, int k0,
    int a_row0, int a_col0, int a_scol0,
    int a_row1, int a_col1, int a_scol1,
    int b_row0, int b_col0, int b_scol0,
    int b_row1, int b_col1, int b_scol1
) {
#if __CUDA_ARCH__ >= 800
    // Load A tile [BM x BK]
    {
        int gm0 = block_m + a_row0;
        int gk0 = k0 + (a_col0 << 3);
        __half* dst0 = &As_stage[a_row0][a_scol0 << 3];
        if constexpr (ALIGNED) {
            cp_async_cg_16(smem_u32addr(dst0), A + static_cast<int64_t>(gm0) * K + gk0);
        } else if (gm0 < M && gk0 < K) {
            cp_async_cg_16(smem_u32addr(dst0), A + static_cast<int64_t>(gm0) * K + gk0);
        } else {
            *reinterpret_cast<uint4*>(dst0) = make_uint4(0, 0, 0, 0);
        }

        int gm1 = block_m + a_row1;
        int gk1 = k0 + (a_col1 << 3);
        __half* dst1 = &As_stage[a_row1][a_scol1 << 3];
        if constexpr (ALIGNED) {
            cp_async_cg_16(smem_u32addr(dst1), A + static_cast<int64_t>(gm1) * K + gk1);
        } else if (gm1 < M && gk1 < K) {
            cp_async_cg_16(smem_u32addr(dst1), A + static_cast<int64_t>(gm1) * K + gk1);
        } else {
            *reinterpret_cast<uint4*>(dst1) = make_uint4(0, 0, 0, 0);
        }
    }
    // Load B tile [BK x BN]
    {
        int gk0 = k0 + b_row0;
        int gn0 = block_n + (b_col0 << 3);
        __half* dst0 = &Bs_stage[b_row0][b_scol0 << 3];
        if constexpr (ALIGNED) {
            cp_async_cg_16(smem_u32addr(dst0), B + static_cast<int64_t>(gk0) * N + gn0);
        } else if (gk0 < K && gn0 < N) {
            cp_async_cg_16(smem_u32addr(dst0), B + static_cast<int64_t>(gk0) * N + gn0);
        } else {
            *reinterpret_cast<uint4*>(dst0) = make_uint4(0, 0, 0, 0);
        }

        int gk1 = k0 + b_row1;
        int gn1 = block_n + (b_col1 << 3);
        __half* dst1 = &Bs_stage[b_row1][b_scol1 << 3];
        if constexpr (ALIGNED) {
            cp_async_cg_16(smem_u32addr(dst1), B + static_cast<int64_t>(gk1) * N + gn1);
        } else if (gk1 < K && gn1 < N) {
            cp_async_cg_16(smem_u32addr(dst1), B + static_cast<int64_t>(gk1) * N + gn1);
        } else {
            *reinterpret_cast<uint4*>(dst1) = make_uint4(0, 0, 0, 0);
        }
    }
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

// High-throughput 3-stage cp.async + XOR-swizzled SMEM + ldmatrix + mma.sync.m16n8k16 kernel.
// Requires row-major contiguous A (M, K) and B (K, N) with K % 8 == 0, N % 8 == 0,
// and 16-byte aligned base pointers.
template <bool ALIGNED>
__global__ __launch_bounds__(256, 2) void mma_tiled_gemm_fp16_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M,
    int N,
    int K,
    int grid_m,
    int grid_n
) {
#if __CUDA_ARCH__ >= 800
    // 3 stages * (128*32 + 32*128) * 2B = 49,152 bytes (48 KB static SMEM).
    __shared__ __align__(16) __half As[STAGES][BM][BK];
    __shared__ __align__(16) __half Bs[STAGES][BK][BN];

    // L2-friendly CTA swizzling (GROUP_M = 8)
    constexpr int GROUP_M = 8;
    int pid = blockIdx.x;
    int num_pid_in_group = GROUP_M * grid_n;
    int group_id = pid / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    int rem = pid % num_pid_in_group;
    int pid_m = first_pid_m + (rem % group_size_m);
    int pid_n = rem / group_size_m;

    int block_m = pid_m * BM;
    int block_n = pid_n * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 1;  // 0..3 -> 32 rows each (2 x m16)
    int warp_n = warp_id & 1;   // 0..1 -> 64 cols each (8 x n8 = 4 x n16)

    // Accumulators: 2 M-tiles x 8 N-tiles x 4 floats = 64 registers/thread
    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    // Precompute cooperative load coordinates (2 x uint4 per thread for A and B)
    int a_row0 = (tid >> 2);
    int a_col0 = (tid & 3);
    int a_scol0 = a_col0 ^ ((a_row0 >> 1) & 3);
    int a_row1 = ((tid + 256) >> 2);
    int a_col1 = ((tid + 256) & 3);
    int a_scol1 = a_col1 ^ ((a_row1 >> 1) & 3);

    int b_row0 = (tid >> 4);
    int b_col0 = (tid & 15);
    int b_scol0 = b_col0 ^ (b_row0 & 7);
    int b_row1 = ((tid + 256) >> 4);
    int b_col1 = ((tid + 256) & 15);
    int b_scol1 = b_col1 ^ (b_row1 & 7);

    int num_k_tiles = (K + BK - 1) / BK;
    int prefetch_stages = min(STAGES - 1, num_k_tiles);
    for (int s = 0; s < prefetch_stages; ++s) {
        load_ab_stage<ALIGNED>(
            As[s], Bs[s], A, B, M, N, K, block_m, block_n, s * BK,
            a_row0, a_col0, a_scol0, a_row1, a_col1, a_scol1,
            b_row0, b_col0, b_scol0, b_row1, b_col1, b_scol1
        );
    }

    int lane_a_row = lane & 15;
    int lane_a_col = lane >> 4;   // 0..1
    int lane_b_row = lane & 15;
    int lane_b_col = lane >> 4;   // 0..1

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int read_stage = kt % STAGES;
        if (kt + 1 < num_k_tiles) {
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();

        int next_kt = kt + STAGES - 1;
        if (next_kt < num_k_tiles) {
            int ws = next_kt % STAGES;
            load_ab_stage<ALIGNED>(
                As[ws], Bs[ws], A, B, M, N, K, block_m, block_n, next_kt * BK,
                a_row0, a_col0, a_scol0, a_row1, a_col1, a_scol1,
                b_row0, b_col0, b_scol0, b_row1, b_col1, b_scol1
            );
        }

        // Compute two k-steps (k=0..15 and k=16..31) inside BK=32
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r = warp_m * 32 + mi * 16 + lane_a_row;
                int c = ks * 2 + lane_a_col;
                int sc = c ^ ((r >> 1) & 3);
                ldmatrix_x4(
                    a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                    smem_u32addr(&As[read_stage][r][sc << 3])
                );
            }

            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                uint32_t b0, b1, b2, b3;
                int r = ks * 16 + lane_b_row;
                int c = warp_n * 8 + nj * 2 + lane_b_col;
                int sc = c ^ (r & 7);
                ldmatrix_x4_trans(
                    b0, b1, b2, b3,
                    smem_u32addr(&Bs[read_stage][r][sc << 3])
                );

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_f32_f16(
                        acc[mi][nj * 2 + 0][0], acc[mi][nj * 2 + 0][1],
                        acc[mi][nj * 2 + 0][2], acc[mi][nj * 2 + 0][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b0, b1
                    );
                    mma_m16n8k16_f32_f16(
                        acc[mi][nj * 2 + 1][0], acc[mi][nj * 2 + 1][1],
                        acc[mi][nj * 2 + 1][2], acc[mi][nj * 2 + 1][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b2, b3
                    );
                }
            }
        }
    }

    // Coalesced __half2 register epilogue (zero SMEM needed)
    int group_id_lane = lane >> 2;
    int tid_in_group = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = block_m + warp_m * 32 + mi * 16 + group_id_lane;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = block_n + warp_n * 64 + ni * 8 + tid_in_group * 2;
            __half2 v01 = __floats2half2_rn(acc[mi][ni][0], acc[mi][ni][1]);
            __half2 v23 = __floats2half2_rn(acc[mi][ni][2], acc[mi][ni][3]);
            if constexpr (ALIGNED) {
                *reinterpret_cast<__half2*>(C + static_cast<int64_t>(r0) * N + c0) = v01;
                *reinterpret_cast<__half2*>(C + static_cast<int64_t>(r1) * N + c0) = v23;
            } else {
                if (c0 < N) {
                    if (r0 < M) {
                        *reinterpret_cast<__half2*>(C + static_cast<int64_t>(r0) * N + c0) = v01;
                    }
                    if (r1 < M) {
                        *reinterpret_cast<__half2*>(C + static_cast<int64_t>(r1) * N + c0) = v23;
                    }
                }
            }
        }
    }
#endif
}

// General strided FP16 GEMM fallback (arbitrary M, N, K >= 1 and arbitrary 2D strides, zero extra copies).
constexpr int FB_BM = 32;
constexpr int FB_BN = 32;
constexpr int FB_BK = 32;

__global__ void strided_tiled_gemm_fp16_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M,
    int N,
    int K,
    int64_t sa_m,
    int64_t sa_k,
    int64_t sb_k,
    int64_t sb_n
) {
    __shared__ float As[FB_BM][FB_BK + 1];
    __shared__ float Bs[FB_BK][FB_BN + 1];

    int block_m = blockIdx.y * FB_BM;
    int block_n = blockIdx.x * FB_BN;
    int tx = threadIdx.x;  // 0..15
    int ty = threadIdx.y;  // 0..15
    int tid = ty * 16 + tx;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += FB_BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int lm = idx >> 5;
            int lk = idx & 31;
            int gm = block_m + lm;
            int gk = k0 + lk;
            As[lm][lk] = (gm < M && gk < K) ? __half2float(A[gm * sa_m + gk * sa_k]) : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 256;
            int lk = idx >> 5;
            int ln = idx & 31;
            int gk = k0 + lk;
            int gn = block_n + ln;
            Bs[lk][ln] = (gk < K && gn < N) ? __half2float(B[gk * sb_k + gn * sb_n]) : 0.0f;
        }
        __syncthreads();

        int r0 = ty * 2;
        int c0 = tx * 2;
        #pragma unroll
        for (int kk = 0; kk < FB_BK; ++kk) {
            float a0 = As[r0][kk];
            float a1 = As[r0 + 1][kk];
            float b0 = Bs[kk][c0];
            float b1 = Bs[kk][c0 + 1];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    int gm0 = block_m + ty * 2;
    int gn0 = block_n + tx * 2;
    if (gm0 < M && gn0 < N) C[static_cast<int64_t>(gm0) * N + gn0] = __float2half(acc00);
    if (gm0 < M && (gn0 + 1) < N) C[static_cast<int64_t>(gm0) * N + (gn0 + 1)] = __float2half(acc01);
    if ((gm0 + 1) < M && gn0 < N) C[static_cast<int64_t>(gm0 + 1) * N + gn0] = __float2half(acc10);
    if ((gm0 + 1) < M && (gn0 + 1) < N) C[static_cast<int64_t>(gm0 + 1) * N + (gn0 + 1)] = __float2half(acc11);
}

}  // namespace

torch::Tensor launch_gemm_fp16(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.dtype() == torch::kFloat16 && b.dtype() == torch::kFloat16, "Inputs must be float16");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "Shape mismatch");

    int M = static_cast<int>(a.size(0));
    int K = static_cast<int>(a.size(1));
    int N = static_cast<int>(b.size(1));

    auto c = torch::empty({M, N}, a.options());
    if (M == 0 || N == 0) {
        return c;
    }
    if (K == 0) {
        c.zero_();
        return c;
    }

    auto stream = c10::cuda::getCurrentCUDAStream(a.device().index());
    const __half* a_ptr = reinterpret_cast<const __half*>(a.data_ptr<at::Half>());
    const __half* b_ptr = reinterpret_cast<const __half*>(b.data_ptr<at::Half>());
    __half* c_ptr = reinterpret_cast<__half*>(c.data_ptr<at::Half>());

    bool a_row_contig = (a.stride(1) == 1 && (M == 1 || a.stride(0) == K));
    bool b_row_contig = (b.stride(1) == 1 && (K == 1 || b.stride(0) == N));
    bool ptrs_aligned = ((reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0) &&
                        ((reinterpret_cast<uintptr_t>(b_ptr) & 15) == 0);

    if (a_row_contig && b_row_contig && ptrs_aligned &&
        (K % 8 == 0) && (N % 8 == 0) && M >= 32 && N >= 32) {
        int grid_m = (M + BM - 1) / BM;
        int grid_n = (N + BN - 1) / BN;
        dim3 block(256);
        dim3 grid(grid_m * grid_n);
        mma_tiled_gemm_fp16_kernel<false><<<grid, block, 0, stream>>>(
            a_ptr, b_ptr, c_ptr, M, N, K, grid_m, grid_n
        );
        return c;
    }

    dim3 block(16, 16);
    dim3 grid((N + FB_BN - 1) / FB_BN, (M + FB_BM - 1) / FB_BM);
    strided_tiled_gemm_fp16_kernel<<<grid, block, 0, stream>>>(
        a_ptr, b_ptr, c_ptr, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1)
    );
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_gemm_fp16", &launch_gemm_fp16, "Tensor Core MMA Tiled FP16 GEMM");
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
        build_dir = os.path.join(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp"), "t3_tiled_gemm_fp16_ext")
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
