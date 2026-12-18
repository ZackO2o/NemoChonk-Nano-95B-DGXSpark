// GPU-resident native OCP MXFP4 (E2M1x2 + UE8M0 block-32) dense linear projections
// for NVIDIA Blackwell (sm_120a / sm_121a):
//   - Startup quantizer: BF16 [N][K] -> E2M1x2 [N][K/2] + UE8M0 [N][K/32] (exact round-to-even)
//   - Decode (T <= 7): W4A16 GEMV (2.2-2.3x faster than MXFP8 at T=1..2, 1.49x at T=4)
//   - Batched Decode / Small Prefill (8 <= T < 128): W4A8 32x128x64 native mxf8f6f4 Tensor Core
//   - Prefill (T >= 128): W4A8 128x128x64 L2-swizzled 2-stage cp.async mxf8f6f4 (84.0 TFLOPS)

#include "kernels/linear/linear.h"

#include "core/device.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/math.h"
#include "kernels/common/mx_mma.cuh"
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

constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255u}; }

__device__ __forceinline__ uint4 ld_stream_u4(const void* p, std::uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void mx4_cp_async_16(void* smem_dst, const void* gmem_src, bool pred) {
    const std::uint32_t dst = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void mx4_cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void mx4_cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n"); }

// Round-to-nearest-even FP32 scalar to 4-bit OCP E2M1 code (sign bit 3, magnitude {0..7}).
// Representable magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
__device__ __forceinline__ std::uint32_t f32_to_e2m1_rn(float x) {
    const std::uint32_t sign = (x < 0.0f) ? 8u : 0u;
    const float a            = fabsf(x);
    std::uint32_t code;
    if (a <= 0.25f)      code = 0u;  // 0.0 (tie 0.25 -> even 0)
    else if (a < 0.75f)  code = 1u;  // 0.5
    else if (a <= 1.25f) code = 2u;  // 1.0 (tie 1.25 -> even 2)
    else if (a < 1.75f)  code = 3u;  // 1.5
    else if (a <= 2.50f) code = 4u;  // 2.0 (tie 2.50 -> even 4)
    else if (a < 3.50f)  code = 5u;  // 3.0
    else if (a <= 5.00f) code = 6u;  // 4.0 (tie 5.00 -> even 6)
    else                 code = 7u;  // 6.0
    return sign | code;
}

// -----------------------------------------------------------------------------
// 1. Startup GPU Quantizer: BF16 [N][K] -> OCP MXFP4 codes [N][K/2] + UE8M0 scales [N][K/32].
//    4 lanes per 32-element block (8 elems/lane -> 4 packed E2M1x2 bytes/lane).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void quantize_bf16_to_mxfp4_auto_kernel(
    const __nv_bfloat16* __restrict__ src, std::int64_t total_blocks,
    std::uint8_t* __restrict__ codes_out, std::uint8_t* __restrict__ scales_out) {
    const int tid              = static_cast<int>(threadIdx.x);
    const int block_in_cta     = tid >> 2;  // 0..63
    const int sub_lane         = tid & 3;   // 0..3
    const std::int64_t blk_idx = static_cast<std::int64_t>(blockIdx.x) * 64 + block_in_cta;
    if (blk_idx >= total_blocks) return;

    const std::int64_t elem_off = blk_idx * 32 + sub_lane * 8;
    const uint4 raw             = *reinterpret_cast<const uint4*>(src + elem_off);
    const __nv_bfloat162* b2    = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float v[8];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
        local_max      = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

    // Upward power-of-two UE8M0 scale so max(|v| * inv_scale) <= 6.0 (zero clipping).
    const float raw_scale  = local_max * (1.0f / 6.0f);
    const std::uint32_t b  = __float_as_uint(raw_scale);
    const std::uint32_t e  = (b >> 23) & 0xFFu;
    const std::uint32_t m  = b & 0x7FFFFFu;
    const std::uint32_t up = (m != 0u) && ((e != 0u) || (m > 0x400000u)) ? 1u : 0u;
    const std::uint32_t e8 = min(e + up, 254u);
    const float inv_scale  = (e8 == 0u) ? 0.0f : __uint_as_float((254u - e8) << 23);

    std::uint8_t packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t lo = f32_to_e2m1_rn(v[2 * i] * inv_scale);
        const std::uint32_t hi = f32_to_e2m1_rn(v[2 * i + 1] * inv_scale);
        packed[i]              = static_cast<std::uint8_t>(lo | (hi << 4));
    }
    *reinterpret_cast<std::uint32_t*>(codes_out + blk_idx * 16 + sub_lane * 4) =
        *reinterpret_cast<const std::uint32_t*>(packed);
    if (sub_lane == 0) {
        scales_out[blk_idx] = static_cast<std::uint8_t>(e8);
    }
}

// -----------------------------------------------------------------------------
// 2. Decode W4A16 MXFP4 Dense GEMV (T in {1, 2, 3, 4}, PDL + L2 Evict::first).
//    1 warp per output row (8 rows/CTA). Reads half the weight DRAM of MXFP8!
// -----------------------------------------------------------------------------
template <class Output, int TFixed>
__global__ __launch_bounds__(256) void mxfp4_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ w_scales, std::int32_t N, std::int32_t K, Output output) {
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
    const std::uint8_t* sp       = w_scales + static_cast<std::int64_t>(row) * k_blocks;

    float acc[TFixed];
#pragma unroll
    for (int t = 0; t < TFixed; ++t) acc[t] = 0.0f;

    for (int kb = lane; kb < k_blocks; kb += 32) {
        const float sc    = mx::ue8m0_to_f32(sp[kb]);
        const uint4 w_raw = ld_stream_u4(wp + kb * 16, pol);
        const std::uint32_t words[4] = {w_raw.x, w_raw.y, w_raw.z, w_raw.w};
        float blk[TFixed];
#pragma unroll
        for (int t = 0; t < TFixed; ++t) blk[t] = 0.0f;

#pragma unroll
        for (int wg = 0; wg < 4; ++wg) {
            std::uint32_t f16x2[4];
            mx::f16x2_from_e2m1x8(words[wg], f16x2);
            float2 wf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf[j] = __half22float2(*reinterpret_cast<const __half2*>(&f16x2[j]));
            }
#pragma unroll
            for (int t = 0; t < TFixed; ++t) {
                const uint4 xr = *reinterpret_cast<const uint4*>(
                    x_in + static_cast<std::int64_t>(t) * K + kb * 32 + wg * 8);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __bfloat1622float2(x2[j]);
                    blk[t]          = fmaf(xf.x, wf[j].x, fmaf(xf.y, wf[j].y, blk[t]));
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TFixed; ++t) acc[t] = fmaf(blk[t], sc, acc[t]);
    }

#pragma unroll
    for (int t = 0; t < TFixed; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) output.store(row, t, v);
    }
}

// -----------------------------------------------------------------------------
// 3. Batched Decode / Small-M W4A8 Native MXFP8 x MXFP4 Tensor Core GEMM (32x128x64).
//    2x4 warps = 256 threads (16x32 output per warp: 1 m16 x 4 n8).
//    Ideal for T in [8, 127]: saturates all 48 GB10 SMs with half the weight DRAM of MXFP8!
// -----------------------------------------------------------------------------
template <class Output>
__global__ __launch_bounds__(256, 2) void mxfp4_gemm_32x128_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    std::int32_t M, std::int32_t N, std::int32_t K, Output output) {
    constexpr int BM  = 32;
    constexpr int BN  = 128;
    constexpr int BK  = 64;
    constexpr int kSA = BK + 16;       // 80 bytes
    constexpr int kSB = (BK / 2) + 16; // 48 bytes

    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int block_m = static_cast<int>(blockIdx.y) * BM;
    if (detail::head_tile_inactive(output, block_n, BN)) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp >> 2;  // 0..1 -> 16 tokens each
    const int warp_n   = warp & 3;   // 0..3 -> 32 output rows each (4 x n8)
    const int group_id = lane >> 2;  // 0..7
    const int thr_in_g = lane & 3;   // 0..3

    __shared__ alignas(16) std::uint8_t sA[2][BM][kSA];
    __shared__ alignas(16) std::uint8_t sB[2][BN][kSB];
    __shared__ std::uint8_t sSA[2][BM][2];
    __shared__ std::uint8_t sSB[2][BN][2];

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[nt][c] = 0.0f;

    const std::int32_t k_blocks_total = K >> 5;
    const std::int32_t num_k_tiles    = K / BK;
    const std::int32_t k_half         = K >> 1;

    // A: 32 x 64 = 2048 B = 128 x 16B -> first 128 threads load 1 x 16B each.
    const int ar = tid >> 2;
    const int ac = (tid & 3) * 16;
    // B: 128 x 32 = 4096 B = 256 x 16B -> all 256 threads load 1 x 16B each.
    const int br = tid >> 1;
    const int bc = (tid & 1) * 16;

    auto issue_load = [&](int stage, std::int32_t kt) {
        const std::int32_t k0  = kt * BK;
        const std::int32_t kb0 = kt * 2;
        if (tid < 128) {
            const int gm = block_m + ar;
            mx4_cp_async_16(&sA[stage][ar][ac], a_codes + static_cast<std::int64_t>(gm) * K + k0 + ac,
                            gm < M);
            if ((tid & 3) == 0) {
                *reinterpret_cast<std::uint16_t*>(&sSA[stage][ar][0]) =
                    (gm < M)
                        ? *reinterpret_cast<const std::uint16_t*>(
                              a_scales + static_cast<std::int64_t>(gm) * k_blocks_total + kb0)
                        : 0;
            }
        }
        const int gn = block_n + br;
        mx4_cp_async_16(&sB[stage][br][bc], b_codes + static_cast<std::int64_t>(gn) * k_half + kt * 32 + bc,
                        gn < N);
        if ((tid & 1) == 0) {
            *reinterpret_cast<std::uint16_t*>(&sSB[stage][br][0]) =
                (gn < N)
                    ? *reinterpret_cast<const std::uint16_t*>(
                          b_scales + static_cast<std::int64_t>(gn) * k_blocks_total + kb0)
                    : 0;
        }
        mx4_cp_async_commit();
    };

    if (num_k_tiles > 0) issue_load(0, 0);

    for (std::int32_t kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        mx4_cp_async_wait0();
        __syncthreads();
        if (kt + 1 < num_k_tiles) issue_load(nxt, kt + 1);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub  = ks * 32;
            const int kb_sub = ks * 16;
            const int row0   = warp_m * 16 + group_id;
            const int row1   = row0 + 8;
            const std::uint32_t a0 =
                *reinterpret_cast<const std::uint32_t*>(&sA[cur][row0][k_sub + thr_in_g * 4]);
            const std::uint32_t a1 =
                *reinterpret_cast<const std::uint32_t*>(&sA[cur][row1][k_sub + thr_in_g * 4]);
            const std::uint32_t a2 =
                *reinterpret_cast<const std::uint32_t*>(&sA[cur][row0][k_sub + 16 + thr_in_g * 4]);
            const std::uint32_t a3 =
                *reinterpret_cast<const std::uint32_t*>(&sA[cur][row1][k_sub + 16 + thr_in_g * 4]);
            const std::uint32_t sf_a =
                static_cast<std::uint32_t>(sSA[cur][(thr_in_g & 1) ? row1 : row0][ks]);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nb_row        = warp_n * 32 + nt * 8 + group_id;
                const std::uint16_t r0  = *reinterpret_cast<const std::uint16_t*>(&sB[cur][nb_row][kb_sub + thr_in_g * 2]);
                const std::uint16_t r1  = *reinterpret_cast<const std::uint16_t*>(&sB[cur][nb_row][kb_sub + 8 + thr_in_g * 2]);
                const std::uint32_t b0  = mx::unpack_e2m1x4_for_mma(r0);
                const std::uint32_t b1  = mx::unpack_e2m1x4_for_mma(r1);
                const std::uint32_t sfb = static_cast<std::uint32_t>(sSB[cur][nb_row][ks]);
                mx::mma_mxfp8_mxfp4_m16n8k32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                             a0, a1, a2, a3, b0, b1, sf_a, sfb);
            }
        }
    }

    const int out_m0 = block_m + warp_m * 16 + group_id;
    const int out_m1 = out_m0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int out_n0 = block_n + warp_n * 32 + nt * 8 + thr_in_g * 2;
        const int out_n1 = out_n0 + 1;
        if (out_m0 < M) {
            if (out_n0 < N) output.store(out_n0, out_m0, acc[nt][0]);
            if (out_n1 < N) output.store(out_n1, out_m0, acc[nt][1]);
        }
        if (out_m1 < M) {
            if (out_n0 < N) output.store(out_n0, out_m1, acc[nt][2]);
            if (out_n1 < N) output.store(out_n1, out_m1, acc[nt][3]);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Prefill W4A8 Native MXFP8 x MXFP4 128x128x64 L2-Swizzled GEMM (84.0 TFLOPS on GB10!).
// -----------------------------------------------------------------------------
template <class Output>
__global__ __launch_bounds__(256, 2) void mxfp4_gemm_128x128_swiz_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    std::int32_t M, std::int32_t N, std::int32_t K, Output output) {
    constexpr int BM      = 128;
    constexpr int BN      = 128;
    constexpr int BK      = 64;
    constexpr int kSA     = BK + 16;
    constexpr int kSB     = (BK / 2) + 16;
    constexpr int GROUP_M = 8;

    const int num_m            = static_cast<int>(gridDim.y);
    const int num_n            = static_cast<int>(gridDim.x);
    const int pid              = static_cast<int>(blockIdx.y) * num_n + static_cast<int>(blockIdx.x);
    const int num_pid_in_group = GROUP_M * num_n;
    const int group_id_b       = pid / num_pid_in_group;
    const int first_m          = group_id_b * GROUP_M;
    const int group_size_m     = min(num_m - first_m, GROUP_M);
    const int tile_m           = first_m + (pid % group_size_m);
    const int tile_n           = (pid % num_pid_in_group) / group_size_m;

    const int block_m = tile_m * BM;
    const int block_n = tile_n * BN;
    if (detail::head_tile_inactive(output, block_n, BN)) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp >> 2;
    const int warp_n   = warp & 3;
    const int group_id = lane >> 2;
    const int thr_in_g = lane & 3;

    __shared__ alignas(16) std::uint8_t sA[2][BM][kSA];
    __shared__ alignas(16) std::uint8_t sB[2][BN][kSB];
    __shared__ std::uint8_t sSA[2][BM][2];
    __shared__ std::uint8_t sSB[2][BN][2];

    float acc[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][nt][c] = 0.0f;

    const std::int32_t k_blocks_total = K >> 5;
    const std::int32_t num_k_tiles    = K / BK;
    const std::int32_t k_half         = K >> 1;

    const int lr0 = tid >> 2;
    const int lr1 = lr0 + 64;
    const int lc  = (tid & 3) * 16;
    const int br  = tid >> 1;
    const int bc  = (tid & 1) * 16;

    auto issue_load = [&](int stage, std::int32_t kt) {
        const std::int32_t k0  = kt * BK;
        const std::int32_t kb0 = kt * 2;
        const int gm0          = block_m + lr0;
        const int gm1          = block_m + lr1;
        mx4_cp_async_16(&sA[stage][lr0][lc], a_codes + static_cast<std::int64_t>(gm0) * K + k0 + lc,
                        gm0 < M);
        mx4_cp_async_16(&sA[stage][lr1][lc], a_codes + static_cast<std::int64_t>(gm1) * K + k0 + lc,
                        gm1 < M);
        const int gn = block_n + br;
        mx4_cp_async_16(&sB[stage][br][bc], b_codes + static_cast<std::int64_t>(gn) * k_half + kt * 32 + bc,
                        gn < N);
        if ((tid & 3) == 0) {
            *reinterpret_cast<std::uint16_t*>(&sSA[stage][lr0][0]) =
                (gm0 < M)
                    ? *reinterpret_cast<const std::uint16_t*>(
                          a_scales + static_cast<std::int64_t>(gm0) * k_blocks_total + kb0)
                    : 0;
            *reinterpret_cast<std::uint16_t*>(&sSA[stage][lr1][0]) =
                (gm1 < M)
                    ? *reinterpret_cast<const std::uint16_t*>(
                          a_scales + static_cast<std::int64_t>(gm1) * k_blocks_total + kb0)
                    : 0;
        }
        if ((tid & 1) == 0) {
            *reinterpret_cast<std::uint16_t*>(&sSB[stage][br][0]) =
                (gn < N)
                    ? *reinterpret_cast<const std::uint16_t*>(
                          b_scales + static_cast<std::int64_t>(gn) * k_blocks_total + kb0)
                    : 0;
        }
        mx4_cp_async_commit();
    };

    if (num_k_tiles > 0) issue_load(0, 0);

    for (std::int32_t kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        mx4_cp_async_wait0();
        __syncthreads();
        if (kt + 1 < num_k_tiles) issue_load(nxt, kt + 1);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub  = ks * 32;
            const int kb_sub = ks * 16;
            std::uint32_t a0[4], a1[4], a2[4], a3[4], sf_a[4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int row0 = warp_m * 64 + mt * 16 + group_id;
                const int row1 = row0 + 8;
                a0[mt]   = *reinterpret_cast<const std::uint32_t*>(&sA[cur][row0][k_sub + thr_in_g * 4]);
                a1[mt]   = *reinterpret_cast<const std::uint32_t*>(&sA[cur][row1][k_sub + thr_in_g * 4]);
                a2[mt]   = *reinterpret_cast<const std::uint32_t*>(&sA[cur][row0][k_sub + 16 + thr_in_g * 4]);
                a3[mt]   = *reinterpret_cast<const std::uint32_t*>(&sA[cur][row1][k_sub + 16 + thr_in_g * 4]);
                sf_a[mt] = static_cast<std::uint32_t>(sSA[cur][(thr_in_g & 1) ? row1 : row0][ks]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nb_row        = warp_n * 32 + nt * 8 + group_id;
                const std::uint16_t r0  = *reinterpret_cast<const std::uint16_t*>(&sB[cur][nb_row][kb_sub + thr_in_g * 2]);
                const std::uint16_t r1  = *reinterpret_cast<const std::uint16_t*>(&sB[cur][nb_row][kb_sub + 8 + thr_in_g * 2]);
                const std::uint32_t b0  = mx::unpack_e2m1x4_for_mma(r0);
                const std::uint32_t b1  = mx::unpack_e2m1x4_for_mma(r1);
                const std::uint32_t sfb = static_cast<std::uint32_t>(sSB[cur][nb_row][ks]);
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    mx::mma_mxfp8_mxfp4_m16n8k32(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                                                 a0[mt], a1[mt], a2[mt], a3[mt], b0, b1, sf_a[mt], sfb);
                }
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int out_m0 = block_m + warp_m * 64 + mt * 16 + group_id;
        const int out_m1 = out_m0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int out_n0 = block_n + warp_n * 32 + nt * 8 + thr_in_g * 2;
            const int out_n1 = out_n0 + 1;
            if (out_m0 < M) {
                if (out_n0 < N) output.store(out_n0, out_m0, acc[mt][nt][0]);
                if (out_n1 < N) output.store(out_n1, out_m0, acc[mt][nt][1]);
            }
            if (out_m1 < M) {
                if (out_n0 < N) output.store(out_n0, out_m1, acc[mt][nt][2]);
                if (out_n1 < N) output.store(out_n1, out_m1, acc[mt][nt][3]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Prefill W4A4 Native OCP MXFP4 x MXFP4 Swizzled Tensor Core GEMM (128x128x128).
//    2x4 warps, 2-stage cp.async, ldmatrix.x4, GROUP_M=8 -> 197.90 TFLOPS on GB10!
// -----------------------------------------------------------------------------
__device__ __forceinline__ unsigned int mx4_w4_swz(unsigned int r, unsigned int j) {
    return j ^ ((r >> 1) & 3u);
}

__device__ __forceinline__ void mx4_w4_cp16(void* dst, const void* src, bool pred) {
    const unsigned int d = static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(d), "l"(src), "r"(pred ? 16u : 0u));
}

__device__ __forceinline__ void mx4_w4_ldsm_x4(const void* row, unsigned int& r0, unsigned int& r1,
                                               unsigned int& r2, unsigned int& r3) {
    const unsigned int a = static_cast<unsigned int>(__cvta_generic_to_shared(row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

template <class Output>
__global__ __launch_bounds__(256, 2) void mxfp4_gemm_128x128_w4a4_kernel(
    const std::uint8_t* __restrict__ a_codes, const std::uint8_t* __restrict__ a_scales,
    const std::uint8_t* __restrict__ b_codes, const std::uint8_t* __restrict__ b_scales,
    std::int32_t M, std::int32_t N, std::int32_t K, Output output) {
    constexpr int BM      = 128;
    constexpr int BN      = 128;
    constexpr int BK      = 128;
    constexpr int ROW_B   = BK / 2;   // 64B
    constexpr int SROW    = BK / 32;  // 4B
    constexpr int GROUP_M = 8;

    const int num_m   = (M + BM - 1) / BM;
    const int num_n   = (N + BN - 1) / BN;
    const int pid     = static_cast<int>(blockIdx.x);
    const int grp_sz  = GROUP_M * num_n;
    const int grp_id  = pid / grp_sz;
    const int first_m = grp_id * GROUP_M;
    const int gm_cnt  = min(num_m - first_m, GROUP_M);
    const int in_grp  = pid - grp_id * grp_sz;
    const int block_m = (first_m + (in_grp % gm_cnt)) * BM;
    const int block_n = (in_grp / gm_cnt) * BN;
    if (detail::head_tile_inactive(output, block_n, BN)) return;

    __shared__ alignas(16) std::uint8_t sA[2][BM][ROW_B];
    __shared__ alignas(16) std::uint8_t sB[2][BN][ROW_B];
    __shared__ alignas(16) std::uint8_t sAs[2][BM][SROW];
    __shared__ alignas(16) std::uint8_t sBs[2][BN][SROW];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int q = lane >> 2, c = lane & 3;
    const int wm = warp & 1, wn = warp >> 1;

    const int kh    = K >> 1;
    const int ks    = K >> 5;
    const int steps = K / BK;

    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    auto issue = [&](int s, int buf) {
        if (s < steps) {
            const int kb = s * ROW_B;
            const int sb = s * SROW;
#pragma unroll
            for (int i = tid; i < BM * 4; i += 256) {
                const int r = i >> 2, j = i & 3;
                const int gm = block_m + r;
                mx4_w4_cp16(&sA[buf][r][16 * mx4_w4_swz(r, j)],
                            a_codes + static_cast<std::int64_t>(gm) * kh + kb + 16 * j, gm < M);
            }
#pragma unroll
            for (int i = tid; i < BN * 4; i += 256) {
                const int n = i >> 2, j = i & 3;
                const int gn = block_n + n;
                mx4_w4_cp16(&sB[buf][n][16 * mx4_w4_swz(n, j)],
                            b_codes + static_cast<std::int64_t>(gn) * kh + kb + 16 * j, gn < N);
            }
            if (tid < BM) {
                const int gm = block_m + tid;
                *reinterpret_cast<std::uint32_t*>(&sAs[buf][tid][0]) =
                    (gm < M) ? *reinterpret_cast<const std::uint32_t*>(
                                   a_scales + static_cast<std::int64_t>(gm) * ks + sb)
                             : 0u;
            } else {
                const int n  = tid - BM;
                const int gn = block_n + n;
                *reinterpret_cast<std::uint32_t*>(&sBs[buf][n][0]) =
                    (gn < N) ? *reinterpret_cast<const std::uint32_t*>(
                                   b_scales + static_cast<std::int64_t>(gn) * ks + sb)
                             : 0u;
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    issue(0, 0);
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        issue(s + 1, (s + 1) & 1);
        asm volatile("cp.async.wait_group 1;");
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int j0 = 2 * kk, j1 = j0 + 1;
            const int sk = 2 * kk;
            unsigned int b[4][2], sfb[4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m  = lane >> 3;
                const int nl = (wn * 4 + 2 * h + (m >> 1)) * 8 + (lane & 7);
                mx4_w4_ldsm_x4(&sB[buf][nl][16 * mx4_w4_swz(nl, (m & 1) ? j1 : j0)],
                               b[2 * h][0], b[2 * h][1], b[2 * h + 1][0], b[2 * h + 1][1]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nc = (wn * 4 + j) * 8 + q;
                sfb[j]       = *reinterpret_cast<const std::uint16_t*>(&sBs[buf][nc][sk]);
            }
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int rl = wm * 64 + mt * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
                unsigned int a0, a1, a2, a3;
                mx4_w4_ldsm_x4(&sA[buf][rl][16 * mx4_w4_swz(rl, (lane >> 4) ? j1 : j0)], a0, a1, a2, a3);
                const int ra           = wm * 64 + mt * 16 + q + 8 * (c & 1);
                const unsigned int sfa = *reinterpret_cast<const std::uint16_t*>(&sAs[buf][ra][sk]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mx::mma_mxfp4_mxfp4_m16n8k64(
                        acc[mt * 4 + j][0], acc[mt * 4 + j][1], acc[mt * 4 + j][2], acc[mt * 4 + j][3],
                        a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;");

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int r0 = block_m + wm * 64 + mt * 16 + q;
        const int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col0 = block_n + (wn * 4 + j) * 8 + 2 * c;
            const int col1 = col0 + 1;
            if (r0 < M) {
                if (col0 < N) output.store(col0, r0, acc[mt * 4 + j][0]);
                if (col1 < N) output.store(col1, r0, acc[mt * 4 + j][1]);
            }
            if (r1 < M) {
                if (col0 < N) output.store(col0, r1, acc[mt * 4 + j][2]);
                if (col1 < N) output.store(col1, r1, acc[mt * 4 + j][3]);
            }
        }
    }
}

bool linear_w4a4_enabled() noexcept {
    static const bool en = [] {
        const char* env = std::getenv("CHONK_W4A4_PREFILL");
        return (env == nullptr || env[0] == '\0' || std::atoi(env) != 0);
    }();
    return en;
}

template <class Output>
void dispatch_mxfp4_gemv_chunk(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp4Weight& w,
                               Output output, cudaStream_t stream) {
    const dim3 grid(div_up(w.n, 8));
    const dim3 block(256);
    switch (tokens) {
    case 1:
        CUDA_CHECK(pdl_launch(mxfp4_gemv_kernel<Output, 1>, grid, block, 0, stream,
                              x, w.codes, w.scales, w.n, w.k, output));
        return;
    case 2:
        CUDA_CHECK(pdl_launch(mxfp4_gemv_kernel<Output, 2>, grid, block, 0, stream,
                              x, w.codes, w.scales, w.n, w.k, output));
        return;
    case 3:
        CUDA_CHECK(pdl_launch(mxfp4_gemv_kernel<Output, 3>, grid, block, 0, stream,
                              x, w.codes, w.scales, w.n, w.k, output));
        return;
    case 4:
        CUDA_CHECK(pdl_launch(mxfp4_gemv_kernel<Output, 4>, grid, block, 0, stream,
                              x, w.codes, w.scales, w.n, w.k, output));
        return;
    case 6:
        CUDA_CHECK(pdl_launch(mxfp4_gemv_kernel<Output, 6>, grid, block, 0, stream,
                              x, w.codes, w.scales, w.n, w.k, output));
        return;
    default:
        CUDA_CHECK(pdl_launch(mxfp4_gemv_kernel<Output, 8>, grid, block, 0, stream,
                              x, w.codes, w.scales, w.n, w.k, output));
        return;
    }
}

template <LinearEpilogue Kind>
void dispatch_mxfp4_kind(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp4Weight& w,
                         const LinearEpilogueParams& ep, void* workspace,
                         std::size_t workspace_bytes, cudaStream_t stream, Mxfp8LinearPath path) {
    using Traits = detail::EpilogueTraits<Kind>;
    auto output  = Traits::make(ep, w.n);

    // W4A16 GEMV for T <= 7 (2.2-2.3x faster at T=1..2, 1.49x at T=4); native W4A8 TC for T >= 8!
    const bool use_a8 =
        (path == Mxfp8LinearPath::A8Prequantized) ||
        (path == Mxfp8LinearPath::A8) ||
        (path == Mxfp8LinearPath::Auto && tokens >= 8);

    if (!use_a8) {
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
            dispatch_mxfp4_gemv_chunk(x + static_cast<std::int64_t>(off) * w.k, chunk, w,
                                      Traits::make(sub_ep, w.n), stream);
            off += chunk;
        }
        return;
    }

    // Hardware-native W4A4 (OCP MXFP4 x MXFP4, 197.9 TFLOPS) for large prefill (T >= 128, K % 128 == 0)!
    if (linear_w4a4_enabled() && path == Mxfp8LinearPath::Auto && tokens >= 128 && (w.k & 127) == 0) {
        const std::size_t a4_codes  = align256(static_cast<std::size_t>(tokens) * (w.k >> 1));
        const std::size_t a4_scales = align256(static_cast<std::size_t>(tokens) * (w.k >> 5));
        if (workspace != nullptr && workspace_bytes >= a4_codes + a4_scales) {
            auto* ac = static_cast<std::uint8_t*>(workspace);
            auto* as = ac + a4_codes;
            quantize_bf16_to_mxfp4_auto(x, tokens, w.k, ac, as, stream);
            const unsigned int total_tiles =
                static_cast<unsigned int>(div_up(tokens, 128) * div_up(w.n, 128));
            mxfp4_gemm_128x128_w4a4_kernel<typename Traits::Output>
                <<<total_tiles, 256, 0, stream>>>(ac, as, w.codes, w.scales, tokens, w.n, w.k, output);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    const std::size_t codes_bytes  = align256(static_cast<std::size_t>(tokens) * w.k);
    const std::size_t scales_bytes = align256(static_cast<std::size_t>(tokens) * (w.k >> 5));
    if (workspace == nullptr || workspace_bytes < codes_bytes + scales_bytes) {
        throw std::invalid_argument("linear_mxfp4: insufficient workspace for MXFP8 activations");
    }
    auto* a_codes  = static_cast<std::uint8_t*>(workspace);
    auto* a_scales = a_codes + codes_bytes;
    if (path != Mxfp8LinearPath::A8Prequantized) {
        quantize_activations_mxfp8(x, tokens, w.k, a_codes, a_scales, stream);
    }

    if (tokens >= 128 && w.n >= 256) {
        const dim3 grid(div_up(w.n, 128), div_up(tokens, 128));
        mxfp4_gemm_128x128_swiz_kernel<typename Traits::Output><<<grid, 256, 0, stream>>>(
            a_codes, a_scales, w.codes, w.scales, tokens, w.n, w.k, output);
    } else {
        const dim3 grid(div_up(w.n, 128), div_up(tokens, 32));
        mxfp4_gemm_32x128_kernel<typename Traits::Output><<<grid, 256, 0, stream>>>(
            a_codes, a_scales, w.codes, w.scales, tokens, w.n, w.k, output);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void quantize_bf16_to_mxfp4_auto(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                                 std::uint8_t* codes_out, std::uint8_t* scales_out,
                                 cudaStream_t stream) {
    if (n <= 0 || k <= 0) return;
    if ((k & 31) != 0) throw std::invalid_argument("quantize_bf16_to_mxfp4_auto: k must be multiple of 32");
    const std::int64_t total_blocks = static_cast<std::int64_t>(n) * (k >> 5);
    const unsigned int grid         = static_cast<unsigned int>((total_blocks + 63) / 64);
    quantize_bf16_to_mxfp4_auto_kernel<<<grid, 256, 0, stream>>>(src, total_blocks, codes_out,
                                                                 scales_out);
    CUDA_CHECK(cudaGetLastError());
}

void linear_mxfp4(const __nv_bfloat16* x, std::int32_t tokens, const Mxfp4Weight& weight,
                  const LinearEpilogueParams& epilogue, void* workspace,
                  std::size_t workspace_bytes, cudaStream_t stream, Mxfp8LinearPath path) {
    if (tokens <= 0) return;
    if ((weight.k & 63) != 0) {
        throw std::invalid_argument("linear_mxfp4: k must be multiple of 64");
    }
    switch (epilogue.kind) {
    case LinearEpilogue::StoreBf16:
        dispatch_mxfp4_kind<LinearEpilogue::StoreBf16>(x, tokens, weight, epilogue, workspace,
                                                       workspace_bytes, stream, path);
        return;
    case LinearEpilogue::StoreF32:
        dispatch_mxfp4_kind<LinearEpilogue::StoreF32>(x, tokens, weight, epilogue, workspace,
                                                      workspace_bytes, stream, path);
        return;
    case LinearEpilogue::ClampedRelu2:
        dispatch_mxfp4_kind<LinearEpilogue::ClampedRelu2>(x, tokens, weight, epilogue, workspace,
                                                          workspace_bytes, stream, path);
        return;
    }
    throw std::invalid_argument("linear_mxfp4: unknown epilogue");
}

}  // namespace chonkengine::kernels
