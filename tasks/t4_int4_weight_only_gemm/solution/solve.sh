#!/bin/bash
set -euo pipefail

mkdir -p /workspace/submission
cat <<'EOF' > /workspace/submission/w4a16_kernel.cu
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace {

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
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

// ============================================================================
// Decode M == 1 (Vectorized 128-bit int4 loads along N, SMEM-cached X, group-hoisted Scales/Zeros)
// ============================================================================
constexpr int DEC1_THREADS = 128;

__global__ void w4a16_decode_m1_vec4_splitk_kernel(
    const __half* __restrict__ X,
    const int32_t* __restrict__ W_packed,
    const __half* __restrict__ Scales,
    const __half* __restrict__ Zeros,
    float* __restrict__ Partial,
    int K,
    int N,
    int group_size,
    int split_k,
    int64_t sx_k
) {
    // Cache up to 256 floats of X per group chunk in SMEM
    __shared__ float s_x[256];

    int n4 = (blockIdx.x * DEC1_THREADS + threadIdx.x) * 4;
    int split = blockIdx.y;

    int num_groups = K / group_size;
    int g_per_split = (num_groups + split_k - 1) / split_k;
    int g_start = split * g_per_split;
    int g_end = min(num_groups, g_start + g_per_split);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    bool active = (n4 < N);

    for (int g = g_start; g < g_end; ++g) {
        int k_group_start = g * group_size;

        // Hoist Scales & Zeros once per group for all 4 columns
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        float zp0 = 0.0f, zp1 = 0.0f, zp2 = 0.0f, zp3 = 0.0f;
        if (active) {
            uint2 sc_u = *reinterpret_cast<const uint2*>(Scales + static_cast<int64_t>(g) * N + n4);
            uint2 zp_u = *reinterpret_cast<const uint2*>(Zeros + static_cast<int64_t>(g) * N + n4);
            __half2 sc_lo = *reinterpret_cast<const __half2*>(&sc_u.x);
            __half2 sc_hi = *reinterpret_cast<const __half2*>(&sc_u.y);
            __half2 zp_lo = *reinterpret_cast<const __half2*>(&zp_u.x);
            __half2 zp_hi = *reinterpret_cast<const __half2*>(&zp_u.y);
            sc0 = __low2float(sc_lo);
            sc1 = __high2float(sc_lo);
            sc2 = __low2float(sc_hi);
            sc3 = __high2float(sc_hi);
            zp0 = __low2float(zp_lo);
            zp1 = __high2float(zp_lo);
            zp2 = __low2float(zp_hi);
            zp3 = __high2float(zp_hi);
        }

        // Process group in chunks of up to 256 K-elements
        for (int k_off = 0; k_off < group_size; k_off += 256) {
            int chunk = min(256, group_size - k_off);
            for (int i = threadIdx.x; i < chunk; i += DEC1_THREADS) {
                s_x[i] = __half2float(X[(k_group_start + k_off + i) * sx_k]);
            }
            __syncthreads();

            if (active) {
                int kp_base = (k_group_start + k_off) >> 3;
                int kp_count = chunk >> 3;
                for (int kp_i = 0; kp_i < kp_count; ++kp_i) {
                    int4 p = *reinterpret_cast<const int4*>(
                        W_packed + static_cast<int64_t>(kp_base + kp_i) * N + n4
                    );
                    int x_base = kp_i << 3;
                    #pragma unroll
                    for (int nib = 0; nib < 8; ++nib) {
                        float xv = s_x[x_base + nib];
                        int shift = nib * 4;
                        float q0 = static_cast<float>((p.x >> shift) & 0xF);
                        float q1 = static_cast<float>((p.y >> shift) & 0xF);
                        float q2 = static_cast<float>((p.z >> shift) & 0xF);
                        float q3 = static_cast<float>((p.w >> shift) & 0xF);
                        acc0 = fmaf(xv, (q0 - zp0) * sc0, acc0);
                        acc1 = fmaf(xv, (q1 - zp1) * sc1, acc1);
                        acc2 = fmaf(xv, (q2 - zp2) * sc2, acc2);
                        acc3 = fmaf(xv, (q3 - zp3) * sc3, acc3);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        *reinterpret_cast<float4*>(Partial + static_cast<int64_t>(split) * N + n4) =
            make_float4(acc0, acc1, acc2, acc3);
    }
}

// ============================================================================
// Decode General M <= 16 (Handles any N, any group_size, SMEM-cached X, group-hoisted Scales/Zeros)
// ============================================================================
constexpr int DEC_THREADS = 128;

__global__ void w4a16_decode_general_splitk_kernel(
    const __half* __restrict__ X,
    const int32_t* __restrict__ W_packed,
    const __half* __restrict__ Scales,
    const __half* __restrict__ Zeros,
    float* __restrict__ Partial,
    int M,
    int K,
    int N,
    int group_size,
    int split_k,
    int64_t sx_m,
    int64_t sx_k
) {
    // Tile 64 K-elements for M <= 16 -> 16 * 64 * 4B = 4 KB SMEM
    __shared__ float s_x[16][64];

    int n = blockIdx.x * DEC_THREADS + threadIdx.x;
    int split = blockIdx.y;
    bool active = (n < N);

    int num_groups = K / group_size;
    int g_per_split = (num_groups + split_k - 1) / split_k;
    int g_start = split * g_per_split;
    int g_end = min(num_groups, g_start + g_per_split);

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    for (int g = g_start; g < g_end; ++g) {
        int k_group_start = g * group_size;
        float sc = active ? __half2float(Scales[static_cast<int64_t>(g) * N + n]) : 0.0f;
        float zp = active ? __half2float(Zeros[static_cast<int64_t>(g) * N + n]) : 0.0f;

        for (int k_off = 0; k_off < group_size; k_off += 64) {
            int chunk = min(64, group_size - k_off);
            int total_x = M * chunk;
            for (int idx = threadIdx.x; idx < total_x; idx += DEC_THREADS) {
                int m = idx / chunk;
                int kk = idx - m * chunk;
                s_x[m][kk] = __half2float(X[m * sx_m + (k_group_start + k_off + kk) * sx_k]);
            }
            __syncthreads();

            if (active) {
                int kp_base = (k_group_start + k_off) >> 3;
                int kp_count = chunk >> 3;
                for (int kp_i = 0; kp_i < kp_count; ++kp_i) {
                    int32_t packed = W_packed[static_cast<int64_t>(kp_base + kp_i) * N + n];
                    int x_base = kp_i << 3;
                    #pragma unroll
                    for (int nib = 0; nib < 8; ++nib) {
                        float q = static_cast<float>((packed >> (nib * 4)) & 0xF);
                        float w = (q - zp) * sc;
                        int kk = x_base + nib;
                        for (int m = 0; m < M; ++m) {
                            acc[m] = fmaf(s_x[m][kk], w, acc[m]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        for (int m = 0; m < M; ++m) {
            Partial[(static_cast<int64_t>(split) * M + m) * N + n] = acc[m];
        }
    }
}

__global__ void w4a16_reduce_splitk_kernel(
    const float* __restrict__ Partial,
    __half* __restrict__ Y,
    int M,
    int N,
    int split_k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += Partial[static_cast<int64_t>(s) * total + idx];
    }
    Y[idx] = __float2half(sum);
}

// ============================================================================
// Prefill (M > 16): Tensor Core MMA (BM=64, BN=128, BK=32, 8 warps, XOR-swizzled SMEM)
// Unpacks every int32 ONCE (all 8 nibbles) with Scales/Zeros hoisted in registers per group!
// ============================================================================
constexpr int PF_BM = 64;
constexpr int PF_BN = 128;
constexpr int PF_BK = 32;

__global__ __launch_bounds__(256, 2) void w4a16_prefill_mma_kernel(
    const __half* __restrict__ X,
    const int32_t* __restrict__ W_packed,
    const __half* __restrict__ Scales,
    const __half* __restrict__ Zeros,
    __half* __restrict__ Y,
    int M,
    int K,
    int N,
    int group_size,
    int64_t sx_m,
    int64_t sx_k,
    bool x_row_contig,
    int grid_m,
    int grid_n
) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __half Xs[PF_BM][PF_BK];
    __shared__ __align__(16) __half Ws[PF_BK][PF_BN];

    // L2 CTA swizzle (GROUP_M = 4)
    constexpr int GROUP_M = 4;
    int pid = blockIdx.x;
    int num_pid_in_group = GROUP_M * grid_n;
    int group_id = pid / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    int rem = pid % num_pid_in_group;
    int pid_m = first_pid_m + (rem % group_size_m);
    int pid_n = rem / group_size_m;

    int block_m = pid_m * PF_BM;
    int block_n = pid_n * PF_BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id >> 2;  // 0..1 -> 32 rows (2 x m16)
    int warp_n = warp_id & 3;   // 0..3 -> 32 cols (4 x n8 = 2 x n16)

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    // Cooperative X load: 256 threads x 8 halfs = 2048 halfs = 64 x 32
    int x_row = tid >> 2;          // 0..63
    int x_col_vec = tid & 3;       // 0..3 (x8 halfs)
    int x_scol_vec = x_col_vec ^ ((x_row >> 1) & 3);
    int gm_x = block_m + x_row;

    // Cooperative W unpack: 256 threads -> each thread owns column ln = tid & 127,
    // half_k = tid >> 7 (0 -> kp_local 0,1; 1 -> kp_local 2,3).
    int w_ln = tid & 127;
    int w_half_k = tid >> 7;
    int gn_w = block_n + w_ln;
    bool w_col_valid = (gn_w < N);
    int w_ln_vec = w_ln >> 3;
    int w_ln_rem = w_ln & 7;

    // Register cache for Scales/Zeros hoisted across K tiles within the same group!
    int cached_g = -1;
    float cached_sc = 0.0f;
    float cached_zp = 0.0f;

    int lane_a_row = lane & 15;
    int lane_a_col = lane >> 4;
    int lane_b_row = lane & 15;
    int lane_b_col = lane >> 4;

    for (int k0 = 0; k0 < K; k0 += PF_BK) {
        // 1. Load X tile [64 x 32] into XOR-swizzled SMEM
        int gk_x = k0 + (x_col_vec << 3);
        __half* x_dst = &Xs[x_row][x_scol_vec << 3];
        if (gm_x < M && gk_x < K) {
            if (x_row_contig) {
                *reinterpret_cast<uint4*>(x_dst) =
                    *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(gm_x) * K + gk_x);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    x_dst[i] = X[gm_x * sx_m + (gk_x + i) * sx_k];
                }
            }
        } else {
            *reinterpret_cast<uint4*>(x_dst) = make_uint4(0, 0, 0, 0);
        }

        // 2. Load 2 int32s of W_packed, unpack all 16 nibbles into XOR-swizzled Ws[32][128]
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int kp_local = w_half_k * 2 + p;
            int k_local_base = kp_local << 3;
            int gk_base = k0 + k_local_base;
            if (w_col_valid && gk_base < K) {
                int g = gk_base / group_size;
                if (g != cached_g) {
                    cached_g = g;
                    cached_sc = __half2float(Scales[static_cast<int64_t>(g) * N + gn_w]);
                    cached_zp = __half2float(Zeros[static_cast<int64_t>(g) * N + gn_w]);
                }
                int32_t packed = W_packed[static_cast<int64_t>(gk_base >> 3) * N + gn_w];
                #pragma unroll
                for (int nib = 0; nib < 8; ++nib) {
                    int row = k_local_base + nib;
                    int scol = ((w_ln_vec ^ (row & 7)) << 3) | w_ln_rem;
                    float q = static_cast<float>((packed >> (nib * 4)) & 0xF);
                    Ws[row][scol] = __float2half((q - cached_zp) * cached_sc);
                }
            } else {
                #pragma unroll
                for (int nib = 0; nib < 8; ++nib) {
                    int row = k_local_base + nib;
                    int scol = ((w_ln_vec ^ (row & 7)) << 3) | w_ln_rem;
                    Ws[row][scol] = __float2half(0.0f);
                }
            }
        }

        __syncthreads();

        // 3. Tensor Core MMA across 2 k-steps (k=0..15 and k=16..31)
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
                    smem_u32addr(&Xs[r][sc << 3])
                );
            }

            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                uint32_t b0, b1, b2, b3;
                int r = ks * 16 + lane_b_row;
                int c = warp_n * 4 + nj * 2 + lane_b_col;
                int sc = c ^ (r & 7);
                ldmatrix_x4_trans(
                    b0, b1, b2, b3,
                    smem_u32addr(&Ws[r][sc << 3])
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

        __syncthreads();
    }

    // 4. Direct register epilogue with full odd-M / odd-N bounds safety
    int group_id_lane = lane >> 2;
    int tid_in_group = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = block_m + warp_m * 32 + mi * 16 + group_id_lane;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = block_n + warp_n * 32 + ni * 8 + tid_in_group * 2;
            if (r0 < M) {
                if (c0 < N) Y[static_cast<int64_t>(r0) * N + c0] = __float2half(acc[mi][ni][0]);
                if (c0 + 1 < N) Y[static_cast<int64_t>(r0) * N + c0 + 1] = __float2half(acc[mi][ni][1]);
            }
            if (r1 < M) {
                if (c0 < N) Y[static_cast<int64_t>(r1) * N + c0] = __float2half(acc[mi][ni][2]);
                if (c0 + 1 < N) Y[static_cast<int64_t>(r1) * N + c0 + 1] = __float2half(acc[mi][ni][3]);
            }
        }
    }
#endif
}

}  // namespace

torch::Tensor launch_w4a16_gemm(
    torch::Tensor x,
    torch::Tensor w_packed,
    torch::Tensor scales,
    torch::Tensor zeros,
    int64_t group_size
) {
    TORCH_CHECK(x.is_cuda() && w_packed.is_cuda() && scales.is_cuda() && zeros.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kFloat16, "x must be float16");
    TORCH_CHECK(w_packed.dtype() == torch::kInt32, "w_packed must be int32");
    TORCH_CHECK(scales.dtype() == torch::kFloat16 && zeros.dtype() == torch::kFloat16, "scales/zeros must be float16");

    auto wp_c = w_packed.contiguous();
    auto sc_c = scales.contiguous();
    auto zp_c = zeros.contiguous();

    int M = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    int N = static_cast<int>(wp_c.size(1));
    int gs = static_cast<int>(group_size);

    auto y = torch::empty({M, N}, x.options());
    if (M == 0 || N == 0) {
        return y;
    }

    auto stream = c10::cuda::getCurrentCUDAStream(x.device().index());
    const __half* x_ptr = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const int32_t* wp_ptr = wp_c.data_ptr<int32_t>();
    const __half* sc_ptr = reinterpret_cast<const __half*>(sc_c.data_ptr<at::Half>());
    const __half* zp_ptr = reinterpret_cast<const __half*>(zp_c.data_ptr<at::Half>());
    __half* y_ptr = reinterpret_cast<__half*>(y.data_ptr<at::Half>());

    int num_groups = K / gs;

    if (M == 1 && (N % 4 == 0) &&
        ((reinterpret_cast<uintptr_t>(wp_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(sc_ptr) & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(zp_ptr) & 7) == 0)) {
        int split_k = std::min(16, std::max(1, num_groups));
        auto partial = torch::empty({split_k, N}, x.options().dtype(torch::kFloat32));
        dim3 block(DEC1_THREADS);
        dim3 grid((N / 4 + DEC1_THREADS - 1) / DEC1_THREADS, split_k);
        w4a16_decode_m1_vec4_splitk_kernel<<<grid, block, 0, stream>>>(
            x_ptr, wp_ptr, sc_ptr, zp_ptr, partial.data_ptr<float>(),
            K, N, gs, split_k, x.stride(1)
        );
        w4a16_reduce_splitk_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
            partial.data_ptr<float>(), y_ptr, 1, N, split_k
        );
        return y;
    }

    if (M <= 16) {
        int split_k = std::min(8, std::max(1, num_groups));
        auto partial = torch::empty({split_k, M, N}, x.options().dtype(torch::kFloat32));
        dim3 block(DEC_THREADS);
        dim3 grid((N + DEC_THREADS - 1) / DEC_THREADS, split_k);
        w4a16_decode_general_splitk_kernel<<<grid, block, 0, stream>>>(
            x_ptr, wp_ptr, sc_ptr, zp_ptr, partial.data_ptr<float>(),
            M, K, N, gs, split_k, x.stride(0), x.stride(1)
        );
        int total = M * N;
        w4a16_reduce_splitk_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            partial.data_ptr<float>(), y_ptr, M, N, split_k
        );
        return y;
    }

    bool x_row_contig = (x.stride(1) == 1 && x.stride(0) == K &&
                         ((reinterpret_cast<uintptr_t>(x_ptr) & 15) == 0));
    int grid_m = (M + PF_BM - 1) / PF_BM;
    int grid_n = (N + PF_BN - 1) / PF_BN;
    dim3 block(256);
    dim3 grid(grid_m * grid_n);
    w4a16_prefill_mma_kernel<<<grid, block, 0, stream>>>(
        x_ptr, wp_ptr, sc_ptr, zp_ptr, y_ptr,
        M, K, N, gs, x.stride(0), x.stride(1), x_row_contig, grid_m, grid_n
    );
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_w4a16_gemm", &launch_w4a16_gemm, "Tensor Core MMA + Vectorized Decode W4A16 GEMM");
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
        build_dir = os.path.join(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp"), "t4_w4a16_gemm_ext")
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
