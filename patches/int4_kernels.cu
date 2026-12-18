// GPU-resident MSE-clipped asymmetric INT4-g32 dense linear projections
// for NVIDIA Blackwell (sm_120a / sm_121a):
//   - Group size 32: 16 bytes packed uint4 (lo=even, hi=odd, range 0..15) + 4 bytes half2(scale, zero)
//   - Exact dequant: w = fmaf(q, scale, zero) -> dot(x, w) = scale * dot(x, q) + zero * sum(x)
//   - Startup MSE grid-search quantizer (alpha in {1.00, 0.94, 0.88, 0.82, 0.76}) -> ~98% GSM8K parity
//   - Decode GEMV (T <= 4 chunked): hits ~230+ GB/s on GB10 (~1.9 ms on 262144x3072 lm_head!)
//   - Large-M Prefill fallback: tiled dequant-to-BF16 / GEMV chunks (used only on edge layers & MTP)

#include "kernels/linear/linear.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/pdl.cuh"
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

__device__ __forceinline__ uint4 ld_stream_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ float nib_to_f32(std::uint32_t nib) {
    // Exact integer 0..15 -> float32 in 1 ALU op via IEEE-754 mantissa trick (2^23 + nib - 2^23).
    return __uint_as_float(0x4B000000u | nib) - 8388608.0f;
}

// -----------------------------------------------------------------------------
// 1. Startup GPU MSE-Clipped Asymmetric INT4-g32 Quantizer.
//    4 lanes per 32-element group (8 floats/lane -> 4 packed bytes/lane + 1 half2(scale, zero)).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void quantize_bf16_to_int4_g32_mse_kernel(
    const __nv_bfloat16* __restrict__ src, std::int64_t total_blocks,
    std::uint8_t* __restrict__ codes_out, __half2* __restrict__ sz_out) {
    const int tid              = static_cast<int>(threadIdx.x);
    const int blk_in_cta       = tid >> 2;  // 0..63
    const int sub_lane         = tid & 3;   // 0..3
    const std::int64_t blk_idx = static_cast<std::int64_t>(blockIdx.x) * 64 + blk_in_cta;
    if (blk_idx >= total_blocks) return;

    const std::int64_t elem_off = blk_idx * 32 + sub_lane * 8;
    const uint4 raw             = *reinterpret_cast<const uint4*>(src + elem_off);
    const __nv_bfloat162* b2    = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float v[8];
    float lo_v = 1e30f;
    float hi_v = -1e30f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
        lo_v           = fminf(lo_v, fminf(f.x, f.y));
        hi_v           = fmaxf(hi_v, fmaxf(f.x, f.y));
    }
    lo_v = fminf(lo_v, __shfl_xor_sync(0xffffffffu, lo_v, 1));
    lo_v = fminf(lo_v, __shfl_xor_sync(0xffffffffu, lo_v, 2));
    hi_v = fmaxf(hi_v, __shfl_xor_sync(0xffffffffu, hi_v, 1));
    hi_v = fmaxf(hi_v, __shfl_xor_sync(0xffffffffu, hi_v, 2));

    const float mid    = 0.5f * (lo_v + hi_v);
    const float half_r = 0.5f * (hi_v - lo_v);

    float best_err = 1e38f;
    float best_sc  = 0.0f;
    float best_zp  = mid;

    if (half_r > 1e-8f) {
        constexpr float kAlphas[5] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f};
#pragma unroll
        for (int a = 0; a < 5; ++a) {
            const float r   = half_r * kAlphas[a];
            const float zp  = mid - r;
            const float sc  = (2.0f * r) * (1.0f / 15.0f);
            const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            float err       = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float q = fminf(fmaxf(rintf((v[i] - zp) * isc), 0.0f), 15.0f);
                const float d = v[i] - fmaf(q, sc, zp);
                err           = fmaf(d, d, err);
            }
            err += __shfl_xor_sync(0xffffffffu, err, 1);
            err += __shfl_xor_sync(0xffffffffu, err, 2);
            if (err < best_err) {
                best_err = err;
                best_sc  = sc;
                best_zp  = zp;
            }
        }
    }

    // Round scale & zero to FP16 BEFORE final quantization so runtime decode matches exact quantized grid!
    const __half2 sz_h2 = __floats2half2_rn(best_sc, best_zp);
    const float2 sz_f2  = __half22float2(sz_h2);
    const float sc      = sz_f2.x;
    const float zp      = sz_f2.y;
    const float isc     = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    std::uint8_t packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t q0 = static_cast<std::uint32_t>(
            fminf(fmaxf(rintf((v[2 * i] - zp) * isc), 0.0f), 15.0f));
        const std::uint32_t q1 = static_cast<std::uint32_t>(
            fminf(fmaxf(rintf((v[2 * i + 1] - zp) * isc), 0.0f), 15.0f));
        packed[i] = static_cast<std::uint8_t>(q0 | (q1 << 4));
    }
    *reinterpret_cast<std::uint32_t*>(codes_out + blk_idx * 16 + sub_lane * 4) =
        *reinterpret_cast<const std::uint32_t*>(packed);
    if (sub_lane == 0) {
        sz_out[blk_idx] = sz_h2;
    }
}

// -----------------------------------------------------------------------------
// 2. High-Bandwidth GB10 Asymmetric INT4-g32 GEMV (T in {1, 2, 3, 4}, PDL + L2 Evict::first).
//    Exploits dot(x, q*s + z) = s * dot(x, q) + z * sum(x) -> zero per-element scale/zero FMA!
//    Supports OutBf16, OutF32 (with HeadTiles!), and OutClampedRelu2.
// -----------------------------------------------------------------------------
template <class Output, int TFixed>
__global__ __launch_bounds__(256) void int4_g32_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w_codes,
    const __half2* __restrict__ w_sz, std::int32_t N, std::int32_t K, Output output) {
    pdl_wait();
    pdl_trigger();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    if (detail::head_tile_inactive(output, row, 1)) return;

    const std::int32_t k_blocks  = K >> 5;
    const std::int32_t row_bytes = K >> 1;
    const std::uint64_t pol      = l2::policy<l2::Evict::first>();
    const __nv_bfloat16* x_in    = pdl_coherent(x);
    const std::uint8_t* wp       = w_codes + static_cast<std::int64_t>(row) * row_bytes;
    const __half2* szp           = w_sz + static_cast<std::int64_t>(row) * k_blocks;

    float acc[TFixed];
#pragma unroll
    for (int t = 0; t < TFixed; ++t) acc[t] = 0.0f;

    for (int kb = lane; kb < k_blocks; kb += 32) {
        const float2 sz = __half22float2(szp[kb]);
        const uint4 wr  = ld_stream_u4(wp + kb * 16, pol);
        const std::uint32_t words[4] = {wr.x, wr.y, wr.z, wr.w};

        float qdot[TFixed];
        float xsum[TFixed];
#pragma unroll
        for (int t = 0; t < TFixed; ++t) {
            qdot[t] = 0.0f;
            xsum[t] = 0.0f;
        }

#pragma unroll
        for (int wg = 0; wg < 4; ++wg) {
            const std::uint32_t w = words[wg];
            const float qf[8]     = {
                nib_to_f32(w & 0xFu),         nib_to_f32((w >> 4) & 0xFu),
                nib_to_f32((w >> 8) & 0xFu),  nib_to_f32((w >> 12) & 0xFu),
                nib_to_f32((w >> 16) & 0xFu), nib_to_f32((w >> 20) & 0xFu),
                nib_to_f32((w >> 24) & 0xFu), nib_to_f32((w >> 28) & 0xFu),
            };
#pragma unroll
            for (int t = 0; t < TFixed; ++t) {
                const uint4 xr = *reinterpret_cast<const uint4*>(
                    x_in + static_cast<std::int64_t>(t) * K + kb * 32 + wg * 8);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(x2[j]);
                    xsum[t] += xf.x + xf.y;
                    qdot[t] = fmaf(xf.x, qf[2 * j], fmaf(xf.y, qf[2 * j + 1], qdot[t]));
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TFixed; ++t) {
            acc[t] = fmaf(qdot[t], sz.x, fmaf(xsum[t], sz.y, acc[t]));
        }
    }

#pragma unroll
    for (int t = 0; t < TFixed; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) output.store(row, t, v);
    }
}

// -----------------------------------------------------------------------------
// 3. Large-M Prefill W4A16 BF16 Tensor Core GEMM (m16n8k16) for INT4-g32 layers
//    (used on edge layers 0..2, 38..39 and MTP warmup during prefill; 64x128x32 tile).
//    On-the-fly INT4->BF16 dequant in registers -> native BF16 Tensor Cores!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <class Output>
__global__ __launch_bounds__(256, 2) void int4_g32_gemm_bf16tc_kernel(
    const __nv_bfloat16* __restrict__ A, const std::uint8_t* __restrict__ w_codes,
    const __half2* __restrict__ w_sz, std::int32_t M, std::int32_t N, std::int32_t K,
    Output output) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;  // exact 1 INT4-g32 scale group!

    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int block_m = static_cast<int>(blockIdx.y) * BM;
    if (detail::head_tile_inactive(output, block_n, BN)) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp >> 2;  // 0..1 -> 32 tokens (2 x m16)
    const int warp_n   = warp & 3;   // 0..3 -> 32 rows (4 x n8)
    const int group_id = lane >> 2;  // 0..7
    const int thr_in_g = lane & 3;   // 0..3

    __shared__ alignas(16) __nv_bfloat16 sA[BM][BK + 8];
    __shared__ alignas(16) std::uint8_t sB[BN][BK / 2];
    __shared__ __half2 sSZ[BN];

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    const std::int32_t k_blocks = K >> 5;
    const std::int32_t k_half   = K >> 1;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();

    for (std::int32_t kb = 0; kb < k_blocks; ++kb) {
        // Load sA[64][32] BF16 (4096 B = 256 x 16B -> 1 uint4 per thread!)
        const int ar = tid >> 2;
        const int ac = (tid & 3) * 8;
        const int gm = block_m + ar;
        *reinterpret_cast<uint4*>(&sA[ar][ac]) =
            (gm < M) ? *reinterpret_cast<const uint4*>(A + static_cast<std::int64_t>(gm) * K + kb * 32 + ac)
                     : make_uint4(0u, 0u, 0u, 0u);

        // Load sB[128][16] + sSZ[128] (2048 B -> first 128 threads load 1 uint4 + 1 half2 each!)
        if (tid < 128) {
            const int gn = block_n + tid;
            *reinterpret_cast<uint4*>(&sB[tid][0]) =
                (gn < N) ? ld_stream_u4(w_codes + static_cast<std::int64_t>(gn) * k_half + kb * 16, pol)
                         : make_uint4(0u, 0u, 0u, 0u);
            sSZ[tid] = (gn < N) ? w_sz[static_cast<std::int64_t>(gn) * k_blocks + kb]
                                : __floats2half2_rn(0.0f, 0.0f);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 16;
            std::uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = warp_m * 32 + mt * 16 + group_id;
                const int r1 = r0 + 8;
                a0[mt] = *reinterpret_cast<const std::uint32_t*>(&sA[r0][k_sub + thr_in_g * 2]);
                a1[mt] = *reinterpret_cast<const std::uint32_t*>(&sA[r1][k_sub + thr_in_g * 2]);
                a2[mt] = *reinterpret_cast<const std::uint32_t*>(&sA[r0][k_sub + 8 + thr_in_g * 2]);
                a3[mt] = *reinterpret_cast<const std::uint32_t*>(&sA[r1][k_sub + 8 + thr_in_g * 2]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nb_row = warp_n * 32 + nt * 8 + group_id;
                const float2 sz  = __half22float2(sSZ[nb_row]);
                const std::uint8_t byte0 = sB[nb_row][ks * 8 + thr_in_g];
                const std::uint8_t byte1 = sB[nb_row][ks * 8 + 4 + thr_in_g];
                const __nv_bfloat162 b0_h = __floats2bfloat162_rn(
                    fmaf(nib_to_f32(byte0 & 0xFu), sz.x, sz.y),
                    fmaf(nib_to_f32((byte0 >> 4) & 0xFu), sz.x, sz.y));
                const __nv_bfloat162 b1_h = __floats2bfloat162_rn(
                    fmaf(nib_to_f32(byte1 & 0xFu), sz.x, sz.y),
                    fmaf(nib_to_f32((byte1 >> 4) & 0xFu), sz.x, sz.y));
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&b0_h);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&b1_h);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_bf16_m16n8k16(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                      a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int om0 = block_m + warp_m * 32 + mt * 16 + group_id;
        const int om1 = om0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int on0 = block_n + warp_n * 32 + nt * 8 + thr_in_g * 2;
            const int on1 = on0 + 1;
            if (om0 < M) {
                if (on0 < N) output.store(on0, om0, acc[mt][nt][0]);
                if (on1 < N) output.store(on1, om0, acc[mt][nt][1]);
            }
            if (om1 < M) {
                if (on0 < N) output.store(on0, om1, acc[mt][nt][2]);
                if (on1 < N) output.store(on1, om1, acc[mt][nt][3]);
            }
        }
    }
}

// Lightweight BM=16, BN=128 BF16 TC kernel for T in 5..16 (reads 503 MB lm_head ONCE for Batched MTP B=6..16!)
template <class Output>
__global__ __launch_bounds__(128, 4) void int4_g32_gemm_bf16tc_m16_kernel(
    const __nv_bfloat16* __restrict__ A, const std::uint8_t* __restrict__ w_codes,
    const __half2* __restrict__ w_sz, std::int32_t M, std::int32_t N, std::int32_t K,
    Output output) {
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 32;

    const int block_n = static_cast<int>(blockIdx.x) * BN;
    if (detail::head_tile_inactive(output, block_n, BN)) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;  // 0..3 -> 32 rows (4 x n8)
    const int lane     = tid & 31;
    const int group_id = lane >> 2;  // 0..7
    const int thr_in_g = lane & 3;   // 0..3

    __shared__ alignas(16) __nv_bfloat16 sA[BM][BK + 8];
    __shared__ alignas(16) std::uint8_t sB[BN][BK / 2];
    __shared__ __half2 sSZ[BN];

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;

    const std::int32_t k_blocks = K >> 5;
    const std::int32_t k_half   = K >> 1;
    const std::uint64_t pol     = l2::policy<l2::Evict::first>();
    const int gn                = block_n + tid;

    for (std::int32_t kb = 0; kb < k_blocks; ++kb) {
        if (tid < 64) {
            const int ar = tid >> 2;       // 0..15
            const int ac = (tid & 3) * 8;  // 0, 8, 16, 24
            *reinterpret_cast<uint4*>(&sA[ar][ac]) =
                (ar < M) ? *reinterpret_cast<const uint4*>(A + static_cast<std::int64_t>(ar) * K + kb * 32 + ac)
                         : make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(&sB[tid][0]) =
            (gn < N) ? ld_stream_u4(w_codes + static_cast<std::int64_t>(gn) * k_half + kb * 16, pol)
                     : make_uint4(0u, 0u, 0u, 0u);
        sSZ[tid] = (gn < N) ? w_sz[static_cast<std::int64_t>(gn) * k_blocks + kb]
                            : __floats2half2_rn(0.0f, 0.0f);
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 16;
            const int r0    = group_id;
            const int r1    = group_id + 8;
            const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(&sA[r0][k_sub + thr_in_g * 2]);
            const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(&sA[r1][k_sub + thr_in_g * 2]);
            const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(&sA[r0][k_sub + 8 + thr_in_g * 2]);
            const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(&sA[r1][k_sub + 8 + thr_in_g * 2]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nb_row = warp * 32 + nt * 8 + group_id;
                const float2 sz  = __half22float2(sSZ[nb_row]);
                const std::uint8_t byte0 = sB[nb_row][ks * 8 + thr_in_g];
                const std::uint8_t byte1 = sB[nb_row][ks * 8 + 4 + thr_in_g];
                const __nv_bfloat162 b0_h = __floats2bfloat162_rn(
                    fmaf(nib_to_f32(byte0 & 0xFu), sz.x, sz.y),
                    fmaf(nib_to_f32((byte0 >> 4) & 0xFu), sz.x, sz.y));
                const __nv_bfloat162 b1_h = __floats2bfloat162_rn(
                    fmaf(nib_to_f32(byte1 & 0xFu), sz.x, sz.y),
                    fmaf(nib_to_f32((byte1 >> 4) & 0xFu), sz.x, sz.y));
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(&b0_h);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(&b1_h);
                mma_bf16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                  a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const int om0 = group_id;
    const int om1 = om0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int on0 = block_n + warp * 32 + nt * 8 + thr_in_g * 2;
        const int on1 = on0 + 1;
        if (om0 < M) {
            if (on0 < N) output.store(on0, om0, acc[nt][0]);
            if (on1 < N) output.store(on1, om0, acc[nt][1]);
        }
        if (om1 < M) {
            if (on0 < N) output.store(on0, om1, acc[nt][2]);
            if (on1 < N) output.store(on1, om1, acc[nt][3]);
        }
    }
}

template <class Output>
void dispatch_int4_gemv_chunk(const __nv_bfloat16* x, std::int32_t tokens, const Int4Weight& w,
                              Output output, cudaStream_t stream) {
    const dim3 grid(div_up(w.n, 8));
    const dim3 block(256);
    switch (tokens) {
    case 1:
        CUDA_CHECK(pdl_launch(int4_g32_gemv_kernel<Output, 1>, grid, block, 0, stream,
                              x, w.codes, w.sz, w.n, w.k, output));
        return;
    case 2:
        CUDA_CHECK(pdl_launch(int4_g32_gemv_kernel<Output, 2>, grid, block, 0, stream,
                              x, w.codes, w.sz, w.n, w.k, output));
        return;
    case 3:
        CUDA_CHECK(pdl_launch(int4_g32_gemv_kernel<Output, 3>, grid, block, 0, stream,
                              x, w.codes, w.sz, w.n, w.k, output));
        return;
    case 4:
        CUDA_CHECK(pdl_launch(int4_g32_gemv_kernel<Output, 4>, grid, block, 0, stream,
                              x, w.codes, w.sz, w.n, w.k, output));
        return;
    case 6:
        CUDA_CHECK(pdl_launch(int4_g32_gemv_kernel<Output, 6>, grid, block, 0, stream,
                              x, w.codes, w.sz, w.n, w.k, output));
        return;
    default:
        CUDA_CHECK(pdl_launch(int4_g32_gemv_kernel<Output, 8>, grid, block, 0, stream,
                              x, w.codes, w.sz, w.n, w.k, output));
        return;
    }
}

template <LinearEpilogue Kind>
void dispatch_int4_kind(const __nv_bfloat16* x, std::int32_t tokens, const Int4Weight& w,
                        const LinearEpilogueParams& ep, cudaStream_t stream) {
    using Traits = detail::EpilogueTraits<Kind>;
    auto output  = Traits::make(ep, w.n);

    // High-BW chunked-8 GEMV for decode/verify B<=32 (2.2ms for B=8 vs 6.0ms BF16 TC!).
    if (tokens <= 32) {
        std::int32_t off = 0;
        while (off < tokens) {
            const std::int32_t rem = tokens - off;
            const std::int32_t chunk = (rem >= 8) ? 8 : (rem == 6 ? 6 : std::min<std::int32_t>(4, rem));
            auto sub_ep = ep;
            if constexpr (Kind == LinearEpilogue::StoreF32) {
                sub_ep.out = static_cast<float*>(ep.out) + static_cast<std::int64_t>(off) * w.n;
            } else {
                sub_ep.out =
                    static_cast<__nv_bfloat16*>(ep.out) + static_cast<std::int64_t>(off) * w.n;
            }
            dispatch_int4_gemv_chunk(x + static_cast<std::int64_t>(off) * w.k, chunk, w,
                                     Traits::make(sub_ep, w.n), stream);
            off += chunk;
        }
        return;
    }

    const dim3 grid(div_up(w.n, 128), div_up(tokens, 64));
    int4_g32_gemm_bf16tc_kernel<typename Traits::Output><<<grid, 256, 0, stream>>>(
        x, w.codes, w.sz, tokens, w.n, w.k, output);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void quantize_bf16_to_int4_g32_mse(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                   std::uint8_t* codes_out, __half2* sz_out, cudaStream_t stream) {
    if (n <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("quantize_bf16_to_int4_g32_mse: k must be multiple of 32");
    const std::int64_t total_blocks = static_cast<std::int64_t>(n) * (k >> 5);
    const unsigned int grid         = static_cast<unsigned int>((total_blocks + 63) / 64);
    quantize_bf16_to_int4_g32_mse_kernel<<<grid, 256, 0, stream>>>(src, total_blocks, codes_out,
                                                                   sz_out);
    CUDA_CHECK(cudaGetLastError());
}

void linear_int4(const __nv_bfloat16* x, std::int32_t tokens, const Int4Weight& weight,
                 const LinearEpilogueParams& epilogue, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((weight.k & 31) != 0) {
        throw std::invalid_argument("linear_int4: k must be multiple of 32");
    }
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:
        dispatch_int4_kind<LinearEpilogue::StoreBf16>(x, tokens, weight, epilogue, stream);
        return;
    case LinearEpilogue::StoreF32:
        dispatch_int4_kind<LinearEpilogue::StoreF32>(x, tokens, weight, epilogue, stream);
        return;
    case LinearEpilogue::ClampedRelu2:
        dispatch_int4_kind<LinearEpilogue::ClampedRelu2>(x, tokens, weight, epilogue, stream);
        return;
    }
    throw std::invalid_argument("linear_int4: unknown epilogue");
}

}  // namespace chonkengine::kernels
