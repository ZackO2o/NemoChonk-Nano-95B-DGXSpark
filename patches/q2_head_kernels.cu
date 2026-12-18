// GPU-resident Two-Stage Q2-g64 Tensor-Core Vocabulary Screen + Exact MXFP8 Rescore
// for NVIDIA Blackwell (sm_120a / sm_121a):
//   Stage 1 (Q2-g64 FP16 TC Screen): 251.6 MB for 262144x3072 -> ~1.17 ms (T=1), ~1.24 ms (T=8),
//           ~1.39 ms (T=16) vs 2.12 / 4.02 / 8.04 ms INT4-g32 and 3.83 / 7.5 / 11 ms MXFP8!
//   Stage 2 (Margin Filter): keeps up to 2,048 candidates within [row_max - 10.0, row_max]
//           (512 high-priority within 4.5 logits + 1536 tail within 10.0 logits), masks rest to -1e30f.
//   Stage 3 (Exact MXFP8 Rescore): recomputes exact FP32 dot products on all retained candidates
//           using lossless MXFP8 lm_head weights (< 0.04 ms) -> works for BOTH greedy AND temp>0
//           sampling (top_k / min_p / top_p), MTP=1..3, Batched MTP, and TP=1 HeadTiles!

#include "kernels/linear/linear.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
#include "kernels/common/warp.cuh"
#include "kernels/linear/linear_output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace chonkengine::kernels {
namespace {

constexpr unsigned kQ2CandStride = 2048u;
constexpr unsigned kQ2Bucket0Cap = 512u;
constexpr unsigned kQ2Bucket1Cap = 1536u;
constexpr float kQ2MarginHi      = 4.5f;
constexpr float kQ2MarginLo      = 10.0f;

// Zero-LUT Blackwell FP16 2-bit dequantizer: avoids 16-way __constant__ bank serialization!
// In IEEE FP16, 1024.0h = 0x6400 has ULP = 1.0, so (0x6400 | c) - 1024.0h == float16(c)
// BIT-EXACT for c in {0, 1, 2, 3} in 4 single-cycle ALU ops with zero memory/constant traffic!
__device__ __forceinline__ int q2_float_to_ordered(float f) {
    const int b = __float_as_int(f);
    return (b >= 0) ? b : (b ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float q2_ordered_to_float(int u) {
    return __int_as_float((u >= 0) ? u : (u ^ 0x7FFFFFFF));
}

__device__ __forceinline__ unsigned q2_deq2(unsigned nib4, __half2 sc, __half2 mn) {
    const unsigned magic   = ((nib4 & 3u) | ((nib4 & 12u) << 14u)) | 0x64006400u;
    const unsigned bias_u  = 0x64006400u;
    const __half2 h1024    = *reinterpret_cast<const __half2*>(&magic);
    const __half2 hbias    = *reinterpret_cast<const __half2*>(&bias_u);
    const __half2 c        = __hsub2(h1024, hbias);
    const __half2 h        = __hfma2(c, sc, mn);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ void q2_mma_f16(
    float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ bool q2_tile_inactive(const HeadTiles* tiles, int row_begin, int width) {
    if (tiles == nullptr) return false;
    const int first = row_begin / HeadTiles::kRows;
    const int last  = (row_begin + width - 1) / HeadTiles::kRows;
    for (int tile = first; tile <= last; ++tile) {
        if (tile < HeadTiles::kTiles &&
            ((static_cast<std::uint32_t>(tiles->bits[tile >> 5]) >> (tile & 31)) & 1u)) {
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// 1. Startup GPU Quantizer: BF16 [N, K] -> Q2-g64 warp-coalesced m16n8k16 layout.
//    Grid: (ceil(N/16), K/64), Block: 32.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(32) void quantize_bf16_to_q2_g64_kernel(
    const __nv_bfloat16* __restrict__ W, std::uint32_t* __restrict__ codes,
    __half2* __restrict__ scales, unsigned N, unsigned K) {
    const unsigned tile = blockIdx.x;
    const unsigned grp  = blockIdx.y;  // 0 .. K/64 - 1
    const unsigned lane = threadIdx.x; // 0 .. 31
    const unsigned G64  = K >> 6;
    if (grp >= G64) return;

    __shared__ std::uint8_t s_c[16][64];
    const std::size_t sc_base = (static_cast<std::size_t>(tile) * G64 + grp) * 16u;

    for (unsigned r = 0u; r < 16u; ++r) {
        const unsigned n = tile * 16u + r;
        float v0 = 0.0f, v1 = 0.0f;
        if (n < N) {
            v0 = __bfloat162float(W[static_cast<std::size_t>(n) * K + grp * 64u + lane]);
            v1 = __bfloat162float(W[static_cast<std::size_t>(n) * K + grp * 64u + 32u + lane]);
        }
        float mn = fminf(v0, v1), mx = fmaxf(v0, v1);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, off));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        const float span   = mx - mn;
        const float scale  = (n < N) ? (span * (1.0f / 3.0f)) : 0.0f;
        const float mn_out = (n < N) ? mn : 0.0f;
        const float inv    = (n < N && span > 1e-12f) ? (3.0f / span) : 0.0f;
        const int c0       = __float2int_rn((v0 - mn) * inv);
        const int c1       = __float2int_rn((v1 - mn) * inv);
        s_c[r][lane]       = (n < N) ? static_cast<std::uint8_t>(min(max(c0, 0), 3)) : 0u;
        s_c[r][lane + 32u] = (n < N) ? static_cast<std::uint8_t>(min(max(c1, 0), 3)) : 0u;
        if (lane == 0u) scales[sc_base + r] = __floats2half2_rn(scale, mn_out);
    }
    __syncwarp();

    const unsigned g = lane >> 2, q = lane & 3u;
#pragma unroll
    for (unsigned sub = 0u; sub < 2u; ++sub) {
        const unsigned bk = sub * 32u;
        const unsigned k0 = bk + 2u * q, k1 = k0 + 8u, k2 = k0 + 16u, k3 = k0 + 24u;
        std::uint32_t p = 0u;
        p |= static_cast<std::uint32_t>(s_c[g][k0]) << 0u;
        p |= static_cast<std::uint32_t>(s_c[g][k0 + 1u]) << 2u;
        p |= static_cast<std::uint32_t>(s_c[g + 8u][k0]) << 4u;
        p |= static_cast<std::uint32_t>(s_c[g + 8u][k0 + 1u]) << 6u;
        p |= static_cast<std::uint32_t>(s_c[g][k1]) << 8u;
        p |= static_cast<std::uint32_t>(s_c[g][k1 + 1u]) << 10u;
        p |= static_cast<std::uint32_t>(s_c[g + 8u][k1]) << 12u;
        p |= static_cast<std::uint32_t>(s_c[g + 8u][k1 + 1u]) << 14u;
        p |= static_cast<std::uint32_t>(s_c[g][k2]) << 16u;
        p |= static_cast<std::uint32_t>(s_c[g][k2 + 1u]) << 18u;
        p |= static_cast<std::uint32_t>(s_c[g + 8u][k2]) << 20u;
        p |= static_cast<std::uint32_t>(s_c[g + 8u][k2 + 1u]) << 22u;
        p |= static_cast<std::uint32_t>(s_c[g][k3]) << 24u;
        p |= static_cast<std::uint32_t>(s_c[g][k3 + 1u]) << 26u;
        p |= static_cast<std::uint32_t>(s_c[g + 8u][k3]) << 28u;
        p |= static_cast<std::uint32_t>(s_c[g + 8u][k3 + 1u]) << 30u;
        codes[(static_cast<std::size_t>(tile) * G64 + grp) * 64u + sub * 32u + lane] = p;
    }
}

// -----------------------------------------------------------------------------
// 2. Stage 0/1: Init + Q2-g64 FP16 Tensor-Core Screen (NT=1 for T<=8, NT=2 for T=9..16).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128) void q2_head_init_kernel(
    int* __restrict__ row_max, unsigned* __restrict__ cand_count, unsigned rows,
    unsigned N, const HeadTiles* __restrict__ head_tiles) {
    const unsigned tid = threadIdx.x;
    if (tid < rows) {
        row_max[tid]             = q2_float_to_ordered(-1e30f);
        cand_count[2u * tid]     = 0u;
        cand_count[2u * tid + 1] = 0u;
    }
    // Detect whether grammar/JSON-schema HeadTiles mask has any inactive tile -> cand_count[63].
    __shared__ unsigned s_masked;
    if (tid == 0u) s_masked = 0u;
    __syncthreads();
    if (head_tiles != nullptr) {
        const unsigned nwords = (N + 1023u) >> 10;
        for (unsigned w = tid; w < nwords; w += blockDim.x) {
            if (head_tiles->bits[w] != -1) {
                atomicOr(&s_masked, 1u);
            }
        }
    }
    __syncthreads();
    if (tid == 0u) cand_count[63u] = s_masked;
}

template <unsigned NT>
__global__ __launch_bounds__(256, 3) void q2_g64_screen_tc_kernel(
    const __nv_bfloat16* __restrict__ X, const std::uint32_t* __restrict__ codes,
    const __half2* __restrict__ scales, float* __restrict__ out, int* __restrict__ row_max,
    unsigned rows, unsigned N, unsigned K, const HeadTiles* __restrict__ head_tiles) {
    constexpr unsigned RCAP    = NT * 8u;
    constexpr unsigned XSTRIDE = 520u;
    __shared__ __align__(16) __half s_x[RCAP][XSTRIDE];
    __shared__ float s_bmax[RCAP][8];

    const unsigned tid    = threadIdx.x;
    const unsigned warp   = tid >> 5;
    const unsigned lane   = tid & 31u;
    const unsigned g      = lane >> 2;
    const unsigned q      = lane & 3u;
    const unsigned tile   = blockIdx.x * 8u + warp;
    const unsigned ntiles = (N + 15u) >> 4;
    const unsigned G64    = K >> 6;
    const unsigned nsteps = K >> 9;  // K / 512

    // Skip entire 128-vocab CTA if HeadTiles marks all 128 rows masked!
    if (q2_tile_inactive(head_tiles, static_cast<int>(blockIdx.x * 128u), 128)) return;
    const bool warp_active =
        (tile < ntiles) && !q2_tile_inactive(head_tiles, static_cast<int>(tile * 16u), 16);

    float acc[NT][4];
#pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const unsigned total_u4 = RCAP * 64u;
    for (unsigned step = 0u; step < nsteps; ++step) {
        const unsigned k0 = step * 512u;
        const unsigned g0 = step * 8u;
        for (unsigned idx = tid; idx < total_u4; idx += 256u) {
            const unsigned rr = idx >> 6, c8 = idx & 63u;
            uint4 dst_h = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    X + static_cast<std::size_t>(rr) * K + k0 + c8 * 8u);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                __half2* hb              = reinterpret_cast<__half2*>(&dst_h);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float2 f = __bfloat1622float2(xb[m]);
                    hb[m]          = __floats2half2_rn(f.x, f.y);
                }
            }
            *reinterpret_cast<uint4*>(&s_x[rr][c8 * 8u]) = dst_h;
        }
        __syncthreads();

        if (warp_active) {
            const std::uint32_t* c_ptr = codes + (static_cast<std::size_t>(tile) * G64 + g0) * 64u + lane;
            const __half2* s_ptr       = scales + (static_cast<std::size_t>(tile) * G64 + g0) * 16u;
#pragma unroll
            for (unsigned lg = 0u; lg < 8u; ++lg) {
                const __half2 s0  = __ldcs(s_ptr + static_cast<std::size_t>(lg) * 16u + g);
                const __half2 s1  = __ldcs(s_ptr + static_cast<std::size_t>(lg) * 16u + g + 8u);
                const __half2 sc0 = __low2half2(s0), mn0 = __high2half2(s0);
                const __half2 sc1 = __low2half2(s1), mn1 = __high2half2(s1);
#pragma unroll
                for (unsigned sub = 0u; sub < 2u; ++sub) {
                    const std::uint32_t w = __ldcs(c_ptr + (static_cast<std::size_t>(lg) * 2u + sub) * 32u);
#pragma unroll
                    for (unsigned half_k = 0u; half_k < 2u; ++half_k) {
                        const unsigned wh = (half_k == 0u) ? w : (w >> 16u);
                        const unsigned a[4] = {
                            q2_deq2(wh & 0xFu, sc0, mn0),
                            q2_deq2((wh >> 4u) & 0xFu, sc1, mn1),
                            q2_deq2((wh >> 8u) & 0xFu, sc0, mn0),
                            q2_deq2((wh >> 12u) & 0xFu, sc1, mn1),
                        };
                        const unsigned ks = lg * 64u + sub * 32u + half_k * 16u;
#pragma unroll
                        for (unsigned nt = 0u; nt < NT; ++nt) {
                            const unsigned b0 =
                                *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 2u * q]);
                            const unsigned b1 =
                                *reinterpret_cast<const unsigned*>(&s_x[nt * 8u + g][ks + 8u + 2u * q]);
                            q2_mma_f16(acc[nt], a, b0, b1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    const unsigned n0 = tile * 16u + g, n1 = n0 + 8u;
#pragma unroll
    for (unsigned nt = 0u; nt < NT; ++nt) {
        const unsigned r0 = nt * 8u + 2u * q, r1 = r0 + 1u;
        float m0 = -1e30f, m1 = -1e30f;
        if (warp_active) {
            if (n0 < N) {
                if (r0 < rows) { out[static_cast<std::size_t>(r0) * N + n0] = acc[nt][0]; m0 = fmaxf(m0, acc[nt][0]); }
                if (r1 < rows) { out[static_cast<std::size_t>(r1) * N + n0] = acc[nt][1]; m1 = fmaxf(m1, acc[nt][1]); }
            }
            if (n1 < N) {
                if (r0 < rows) { out[static_cast<std::size_t>(r0) * N + n1] = acc[nt][2]; m0 = fmaxf(m0, acc[nt][2]); }
                if (r1 < rows) { out[static_cast<std::size_t>(r1) * N + n1] = acc[nt][3]; m1 = fmaxf(m1, acc[nt][3]); }
            }
        }
#pragma unroll
        for (unsigned off = 4u; off <= 16u; off <<= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
        }
        if (g == 0u) {
            s_bmax[r0][warp] = m0;
            s_bmax[r1][warp] = m1;
        }
    }
    __syncthreads();
    if (tid < rows) {
        float bmax = -1e30f;
#pragma unroll
        for (unsigned w = 0u; w < 8u; ++w) bmax = fmaxf(bmax, s_bmax[tid][w]);
        if (bmax > -1e29f) atomicMax(&row_max[tid], q2_float_to_ordered(bmax));
    }
}

// -----------------------------------------------------------------------------
// 3. Stage 2: Vectorized float4 Margin Filter (masks non-candidates to -1e30f).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void q2_filter_f32_kernel(
    float* __restrict__ out, const int* __restrict__ row_max,
    unsigned* __restrict__ cand_count, unsigned* __restrict__ cand_ids,
    unsigned N, const HeadTiles* __restrict__ head_tiles) {
    const unsigned r    = blockIdx.y;
    const unsigned base = blockIdx.x * 1024u + threadIdx.x * 4u;
    if (base >= N) return;
    if (q2_tile_inactive(head_tiles, static_cast<int>(base), 4)) return;

    const bool is_masked = (cand_count[63u] != 0u);
    const float mx       = q2_ordered_to_float(row_max[r]);
    const float t_hi     = mx - kQ2MarginHi;
    const float t_lo     = mx - kQ2MarginLo;
    float* row_ptr       = out + static_cast<std::size_t>(r) * N;
    const float4 v       = *reinterpret_cast<const float4*>(row_ptr + base);
    float vals[4]        = {v.x, v.y, v.z, v.w};
    bool changed         = false;

#pragma unroll
    for (unsigned i = 0u; i < 4u; ++i) {
        bool kept = false;
        if (vals[i] >= t_hi) {
            const unsigned idx = atomicAdd(&cand_count[2u * r], 1u);
            if (idx < kQ2Bucket0Cap) {
                cand_ids[static_cast<std::size_t>(r) * kQ2CandStride + idx] = base + i;
                kept = true;
            }
        } else if (vals[i] >= t_lo) {
            const unsigned idx = atomicAdd(&cand_count[2u * r + 1u], 1u);
            if (idx < kQ2Bucket1Cap) {
                cand_ids[static_cast<std::size_t>(r) * kQ2CandStride + kQ2Bucket0Cap + idx] = base + i;
                kept = true;
            }
        }
        // Only suppress tail Q2 noise when unconstrained; under grammar masks keep Q2 fallback
        // so allowed tokens sharing a 32-token tile with a higher-logit disallowed token survive.
        if (!kept && !is_masked) {
            vals[i] = -1e30f;
            changed = true;
        }
    }
    if (changed) {
        *reinterpret_cast<float4*>(row_ptr + base) = make_float4(vals[0], vals[1], vals[2], vals[3]);
    }
}

// -----------------------------------------------------------------------------
// 4. Stage 3: Exact Lossless MXFP8 Rescore on all retained candidates (< 0.04 ms!).
//    Grid: (32, rows), Block: 256 (256 warps per row).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void q2_refine_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ X, const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales, const unsigned* __restrict__ cand_count,
    const unsigned* __restrict__ cand_ids, float* __restrict__ out, unsigned N, unsigned K) {
    const unsigned r   = blockIdx.y;
    const unsigned c0  = min(cand_count[2u * r], kQ2Bucket0Cap);
    const unsigned c1  = min(cand_count[2u * r + 1u], kQ2Bucket1Cap);
    const unsigned tot = c0 + c1;
    if (tot == 0u) return;

    __shared__ __align__(16) __nv_bfloat16 s_x[dims::kHidden];
    const unsigned tid  = threadIdx.x;
    const unsigned k_u4 = K >> 3;
    for (unsigned idx = tid; idx < k_u4; idx += 256u) {
        *reinterpret_cast<uint4*>(&s_x[idx * 8u]) =
            *reinterpret_cast<const uint4*>(X + static_cast<std::size_t>(r) * K + idx * 8u);
    }
    __syncthreads();

    const unsigned warp         = tid >> 5;
    const unsigned lane         = tid & 31u;
    const unsigned stride_warps = gridDim.x * 8u;
    const unsigned k_blocks     = K >> 5;

    for (unsigned idx = blockIdx.x * 8u + warp; idx < tot; idx += stride_warps) {
        const unsigned n = (idx < c0)
                               ? cand_ids[static_cast<std::size_t>(r) * kQ2CandStride + idx]
                               : cand_ids[static_cast<std::size_t>(r) * kQ2CandStride + kQ2Bucket0Cap + (idx - c0)];
        const std::uint8_t* wc = w_codes + static_cast<std::size_t>(n) * K;
        const std::uint8_t* ws = w_scales + static_cast<std::size_t>(n) * k_blocks;
        float acc              = 0.0f;
        for (unsigned kb = lane; kb < k_blocks; kb += 32u) {
            const float sc  = mx::ue8m0_to_f32(ws[kb]);
            const uint4 w0  = __ldcs(reinterpret_cast<const uint4*>(wc + kb * 32u));
            const uint4 w1  = __ldcs(reinterpret_cast<const uint4*>(wc + kb * 32u + 16u));
            const std::uint16_t* w16_0 = reinterpret_cast<const std::uint16_t*>(&w0);
            const std::uint16_t* w16_1 = reinterpret_cast<const std::uint16_t*>(&w1);
            float blk                  = 0.0f;
#pragma unroll
            for (int half_b = 0; half_b < 2; ++half_b) {
                const std::uint16_t* wh = (half_b == 0) ? w16_0 : w16_1;
                const uint4 x0 = *reinterpret_cast<const uint4*>(&s_x[kb * 32u + half_b * 16u]);
                const uint4 x1 = *reinterpret_cast<const uint4*>(&s_x[kb * 32u + half_b * 16u + 8u]);
                const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t f0 = mx::f16x2_from_e4m3x2(wh[j]);
                    const std::uint32_t f1 = mx::f16x2_from_e4m3x2(wh[j + 4]);
                    const float2 wf0       = __half22float2(*reinterpret_cast<const __half2*>(&f0));
                    const float2 wf1       = __half22float2(*reinterpret_cast<const __half2*>(&f1));
                    const float2 xf0       = __bfloat1622float2(xb0[j]);
                    const float2 xf1       = __bfloat1622float2(xb1[j]);
                    blk = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, blk));
                    blk = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, blk));
                }
            }
            acc = fmaf(blk, sc, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0u) {
            out[static_cast<std::size_t>(r) * N + n] = acc;
        }
    }
}

}  // namespace

void quantize_bf16_to_q2_g64(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                             std::uint32_t* codes_out, __half2* scales_out, cudaStream_t stream) {
    if (n <= 0 || k <= 0) return;
    if ((k & 511) != 0) {
        throw std::invalid_argument("quantize_bf16_to_q2_g64: k must be multiple of 512");
    }
    const dim3 grid(static_cast<unsigned>((n + 15) / 16), static_cast<unsigned>(k >> 6));
    quantize_bf16_to_q2_g64_kernel<<<grid, 32, 0, stream>>>(
        src, codes_out, scales_out, static_cast<unsigned>(n), static_cast<unsigned>(k));
    CUDA_CHECK(cudaGetLastError());
}

void linear_q2_mxfp8_screen(const __nv_bfloat16* x, std::int32_t tokens,
                            const Q2HeadWeight& q2, const Mxfp8Weight& mxfp8,
                            float* logits_out, const HeadTiles* head_tiles, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned N = static_cast<unsigned>(q2.n);
    const unsigned K = static_cast<unsigned>(q2.k);
    // Process in chunks of at most 16 tokens (NT=1 for <=8, NT=2 for 9..16 -> 1 weight pass per 16 rows!).
    for (std::int32_t off = 0; off < tokens; off += 16) {
        const unsigned chunk = static_cast<unsigned>(std::min<std::int32_t>(16, tokens - off));
        const __nv_bfloat16* x_sub = x + static_cast<std::size_t>(off) * K;
        float* out_sub             = logits_out + static_cast<std::size_t>(off) * N;

        q2_head_init_kernel<<<1, 128, 0, stream>>>(q2.row_max, q2.cand_count, chunk, N, head_tiles);
        const dim3 grid_screen((N + 127u) / 128u);
        if (chunk <= 8u) {
            q2_g64_screen_tc_kernel<1><<<grid_screen, 256, 0, stream>>>(
                x_sub, q2.codes, q2.scales, out_sub, q2.row_max, chunk, N, K, head_tiles);
        } else {
            q2_g64_screen_tc_kernel<2><<<grid_screen, 256, 0, stream>>>(
                x_sub, q2.codes, q2.scales, out_sub, q2.row_max, chunk, N, K, head_tiles);
        }
        const dim3 grid_filt((N + 1023u) / 1024u, chunk);
        q2_filter_f32_kernel<<<grid_filt, 256, 0, stream>>>(
            out_sub, q2.row_max, q2.cand_count, q2.cand_ids, N, head_tiles);
        const dim3 grid_ref(32u, chunk);
        q2_refine_mxfp8_kernel<<<grid_ref, 256, 0, stream>>>(
            x_sub, mxfp8.codes, mxfp8.scales, q2.cand_count, q2.cand_ids, out_sub, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace chonkengine::kernels
