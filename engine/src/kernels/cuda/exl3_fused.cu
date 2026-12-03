// src/kernels/cuda/exl3_fused.cu - fused EXL3 trellis decode-GEMV (no W materialized) and the grouped
// routed-expert FFN that reads the canonical lossless blob straight from wherever it lives in VRAM
// (expert-cache slot, resident arena, staging buffer).
//
// Same arithmetic contract as the verified scalar codec (src/kernels/cpu/exl3.cpp) and the CPU expert
// FFN (src/kernels/cpu/exl3_expert.cpp), so a GPU hit reproduces a CPU miss up to f32 summation order:
//   x -> fp16 -> * suh (f32) -> H128 -> sum_i xh[i] * W_hat[i][j] (f32) -> H128 -> * svh
//   expert: h = silu(gate) * up (f32) -> fp16 -> down
// W_hat values are decoded per 16x16 tile in registers with ExLlamaV3's funnel-window read and the
// procedural codebook (mul1 / mcg / 3inst), exactly the reference formulas.
//
// Layout (EXL3 / safetensors order, no repacking): trellis [ki][nj][16*K] uint16; inside a tile, stored
// position p (0..255) holds W_hat[r][c] with lane t = p/8, j = p%8, r = (t%4)*2 + {0,1,8,9}[j%4],
// c = t/4 + 8*(j/4) (tensor_core_perm).  One wave32 decodes one tile: lane t owns positions 8t..8t+7.
//
// Part of the Strata PR20 EXL3 port (EXL3-PORT-GUIDE.md §2.D/§4 P2).  Written for this port; the tile
// math follows ExLlamaV3 (MIT) as already ported in exl3.cpp.
#include "strata/kernels/exl3.hpp"

#if defined(STRATA_USE_HIP)
#include "strata/hip_compat/cuda_runtime.h"
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

#ifndef EXL3_GEMV_U
#define EXL3_GEMV_U 1   // tiles in flight per wave (A/B tools/build_exl3_fused_ab.cmd: 1 best on gfx1201 warm, routed 422 vs 246 GB/s at 4)
#endif
constexpr int kWaves = 8;            // waves per GEMV block (split-K inside the block)
constexpr int kThreads = kWaves * 32;

// fp16 helpers: the HIP arm is the clang _Float16 arithmetic this file has always used (the text is unchanged, so the
// HIP build compiles the same code); the CUDA arm reaches the same round-to-nearest-even fp16 values through
// <cuda_fp16.h> (nvcc has neither _Float16 nor the AMDGCN builtins).
#if defined(STRATA_USE_HIP)
__device__ __forceinline__ float half_round(float v) { return (float) (_Float16) v; }
__device__ __forceinline__ float h16(uint16_t h) { _Float16 f; memcpy(&f, &h, 2); return (float) f; }
#else
__device__ __forceinline__ float half_round(float v) { return __half2float(__float2half_rn(v)); }
__device__ __forceinline__ float h16(uint16_t h) { return __half2float(__ushort_as_half(h)); }
#endif
// the two expressions that are a builtin on one backend and a device intrinsic on the other (macros, so the HIP
// expansion is the original token sequence)
#if defined(STRATA_USE_HIP)
#define EXL3_FMAF(a, b, c) __builtin_fmaf(a, b, c)
#define EXL3_SHFL_XOR(v, mask) __shfl_xor(v, mask)
#else
#define EXL3_FMAF(a, b, c) __fmaf_rn(a, b, c)
#define EXL3_SHFL_XOR(v, mask) __shfl_xor_sync(0xFFFFFFFFu, v, mask)
#endif

__device__ __forceinline__ uint32_t lop3_dev(uint32_t a, uint32_t b, uint32_t c, uint32_t imm) {
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t t = ((imm >> i) & 1) ? ~0u : 0u;
        r |= t & ((i & 4) ? a : ~a) & ((i & 2) ? b : ~b) & ((i & 1) ? c : ~c);
    }
    return r;
}

// The codebook value of one 16-bit window, as the float of the fp16 the reference produces.
template <int CB>
__device__ __forceinline__ float decode_value(uint32_t w) {
    if constexpr (CB == 2) {   // mul1
        const uint32_t x = w * 0x83DCD12Du;
        const uint32_t s = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
        // h2f(0x6400 + s) == 1024 + s exactly for s <= 1020
        return half_round(EXL3_FMAF(1024.0f + (float) s, 0.0067672729492187500f, -10.3828125f));
    } else {
        uint32_t x = w;
        if constexpr (CB == 1) x *= 0xCBAC1FEDu; else x = x * 89226354u + 64248484u;
        x = lop3_dev(x, 0x8FFF8FFFu, 0x3B603B60u, 0x6Au);
        return half_round(h16((uint16_t) (x & 0xFFFF)) + h16((uint16_t) (x >> 16)));
    }
}

#if defined(STRATA_USE_HIP)
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
// two mul1 codebook values from two windows: byte sums by v_sad_u8, the affine map as one packed fp16 fma
__device__ __forceinline__ void decode_pair_mul1(uint32_t wa, uint32_t wb, float& va, float& vb) {
    const uint32_t sa = __builtin_amdgcn_sad_u8(wa * 0x83DCD12Du, 0u, 0x6400u);
    const uint32_t sb = __builtin_amdgcn_sad_u8(wb * 0x83DCD12Du, 0u, 0x6400u);
    const uint32_t packed = sa | (sb << 16);
    half2_t h;
    memcpy(&h, &packed, 4);
    const half2_t r = __builtin_elementwise_fma(h, half2_t{(_Float16) 0.0067672729492187500f, (_Float16) 0.0067672729492187500f},
                                                half2_t{(_Float16) -10.3828125f, (_Float16) -10.3828125f});
    va = (float) r.x;
    vb = (float) r.y;
}
__device__ __forceinline__ half2_t decode_pair_mul1_h2(uint32_t wa, uint32_t wb) {
    const uint32_t sa = __builtin_amdgcn_sad_u8(wa * 0x83DCD12Du, 0u, 0x6400u);
    const uint32_t sb = __builtin_amdgcn_sad_u8(wb * 0x83DCD12Du, 0u, 0x6400u);
    const uint32_t packed = sa | (sb << 16);
    half2_t h;
    memcpy(&h, &packed, 4);
    return __builtin_elementwise_fma(h, half2_t{(_Float16) 0.0067672729492187500f, (_Float16) 0.0067672729492187500f},
                                     half2_t{(_Float16) -10.3828125f, (_Float16) -10.3828125f});
}
#endif
template <int CB>
__device__ __forceinline__ void decode_pair(uint32_t wa, uint32_t wb, float& va, float& vb) {
#if defined(STRATA_USE_HIP)
    if constexpr (CB == 2) decode_pair_mul1(wa, wb, va, vb);
    else { va = decode_value<CB>(wa); vb = decode_value<CB>(wb); }
#else
    // CUDA arm: decode_value<2> is the codec's own mul1 formula (the fp16-rounded reference value the CPU codec
    // defines) for both windows; __builtin_amdgcn_sad_u8 and the packed ext-vector fma do not exist here.
    va = decode_value<CB>(wa); vb = decode_value<CB>(wb);
#endif
}

// words a lane must load for its 8 windows (exact, over all 32 lanes) for integer K
__host__ __device__ constexpr int lane_words(int K) {
    int need = 0;
    for (int L = 0; L < 32; ++L) {
        const int s = (8 * L + 1) * K - 16 + 256 * K;
        const int last = (s & 31) + 7 * K + 16;   // one past the last bit the 8th window reads, from word iF
        const int w = (last + 31) / 32;
        need = w > need ? w : need;
    }
    return need;
}

// 16 bits starting at big-endian bit offset `off` (0..112) of the 128-bit string w0|w1|w2|w3.
__device__ __forceinline__ uint32_t window_at(uint64_t hi, uint64_t lo, int off) {
    uint64_t v;
    if (off < 64) v = off ? ((hi << off) | (lo >> (64 - off))) : hi;
    else v = lo << (off - 64);
    return (uint32_t) (v >> 48);
}

// ---------------------------------------------------------------------------------------------------
// z[t][j] = sum_i xh[t][i] * W_hat[i][j] for M rows.  blockIdx.x = job * nj + tn; blockIdx.y = role.
// A job's trellis is either `trellis` (dense) or blobs[job] + toff[role] (experts; a null blob skips).
// ---------------------------------------------------------------------------------------------------
struct GemvArgs {
    const uint16_t* trellis[2] = {nullptr, nullptr};   // direct (no blob table): per-role matrix
    const uint8_t* const* blobs = nullptr;       // experts: per-job blob base
    uint64_t toff[2] = {0, 0};                   // per-role trellis offset inside a blob
    const float* xh = nullptr;                   // [job][role][M][ki*16]
    float* z = nullptr;                          // [job][role][M][nj*16]
    long xh_job = 0, xh_role = 0, xh_row = 0;
    long z_job = 0, z_role = 0, z_row = 0;
    int ki = 0, nj = 0, rows = 1;
    const int* d_n = nullptr;                    // optional device job count (capacity-sized grids)
    // grouped (verify plan): job g covers entries [gstart[g], gstart[g+1]) - its rows - which share one blob; the
    // xh / z arrays are per ENTRY (entry stride xh_job / z_job, rows consecutive entries)
    const int32_t* gstart = nullptr;
    int only = 0;                                // grouped: 1 = only the one-row groups, 2 = only the others, 0 = all
    // fused prologues (#627-style launch fusion, grouped decode): the block builds its own input rows in LDS.
    // 1 = gate/up: xh = H128(f16(x[tok]) * suh_role) * scale (moe_prescale_gu_kernel's formula);
    // 2 = down: xh = H128(f16(silu(g) * u) * suh_d) * scale, g/u = H128(z) * scale * svh (moe_mid_kernel's formula)
    const float* fx = nullptr; long fx_row = 0;  // 1: the token rows
    const int32_t* ftok = nullptr;               // 1: per entry, its token
    uint64_t fsuh[2] = {0, 0};                   // 1: gate / up suh offsets in the blob
    const float* fz = nullptr;                   // 2: z_gu [entry][2][FF]
    uint64_t fsvh_g = 0, fsvh_u = 0, fsuh_d = 0; // 2: offsets in the blob
    const uint16_t* fsuh_m = nullptr;            // 3 (dense): the matrix's suh; fx / fx_row its input rows
};

#if defined(STRATA_USE_HIP)
__device__ __forceinline__ float h16f(uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }
#else
__device__ __forceinline__ float h16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
#endif
__device__ __forceinline__ void fwht128_lanes_g(float (&x)[4], int lane) {   // = fwht128_lanes (defined below), normalized
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float o = EXL3_SHFL_XOR(x[q], h);
            x[q] = (lane & h) ? (o - x[q]) : (x[q] + o);
        }
    }
    const float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
    x[0] = a0 + a2; x[2] = a0 - a2; x[1] = a1 + a3; x[3] = a1 - a3;
#pragma unroll
    for (int q = 0; q < 4; ++q) x[q] *= 0.08838834764831844055f;
}

template <int K, int CB, int M, int FUSE = 0, bool X16 = false>
__global__ void __launch_bounds__(kThreads) gemv_tiles_kernel(GemvArgs a) {
    const int job = blockIdx.x / a.nj, tn = blockIdx.x % a.nj, role = blockIdx.y;
    if (a.d_n != nullptr && job >= *a.d_n) return;
    const uint16_t* trellis = a.trellis[role];
    if (a.blobs != nullptr) {
        const uint8_t* b = a.blobs[job];
        if (b == nullptr) return;
        trellis = (const uint16_t*) (b + a.toff[role]);
    }
    int rows = a.rows;
    long ebase = job;
    if (a.gstart != nullptr) {
        ebase = a.gstart[job];
        const int cnt = a.gstart[job + 1] - (int) ebase;
        if ((a.only == 1 && cnt != 1) || (a.only == 2 && cnt < 2)) return;
        rows = cnt < M ? cnt : M;
        if (rows <= 0) return;
    }
    const float* xh = a.xh + ebase * a.xh_job + role * a.xh_role;
    float* z = a.z + ebase * a.z_job + role * a.z_role;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    long xrow = a.xh_row;
    if constexpr (FUSE == 1 || FUSE == 2) {
        extern __shared__ float fxs[];
        const int KD = a.ki * 16, NC = KD / 128;
        const uint8_t* bb = (const uint8_t*) trellis - a.toff[role];   // the group's blob
        for (int w = wave; w < rows * NC; w += kWaves) {
            const int t = w / NC, c = w % NC, i0 = c * 128 + lane;
            float v[4];
            if constexpr (FUSE == 1) {
                const uint16_t* suh = (const uint16_t*) (bb + a.fsuh[role]);
                const float* xr = a.fx + (size_t) a.ftok[ebase + t] * a.fx_row;
#pragma unroll
                for (int q = 0; q < 4; ++q) v[q] = half_round(xr[i0 + 32 * q]) * h16f(suh[i0 + 32 * q]);
                fwht128_lanes_g(v, lane);
            } else {
                const float* zg = a.fz + ((size_t) (ebase + t) * 2 + 0) * KD;
                const float* zu = zg + KD;
                const uint16_t* svg = (const uint16_t*) (bb + a.fsvh_g);
                const uint16_t* svu = (const uint16_t*) (bb + a.fsvh_u);
                const uint16_t* sud = (const uint16_t*) (bb + a.fsuh_d);
                float g[4], u[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) { g[q] = zg[i0 + 32 * q]; u[q] = zu[i0 + 32 * q]; }
                fwht128_lanes_g(g, lane);
                fwht128_lanes_g(u, lane);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float gv = g[q] * h16f(svg[i0 + 32 * q]), uv = u[q] * h16f(svu[i0 + 32 * q]);
                    v[q] = half_round((gv / (1.0f + expf(-gv))) * uv) * h16f(sud[i0 + 32 * q]);
                }
                fwht128_lanes_g(v, lane);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) fxs[(size_t) t * KD + i0 + 32 * q] = v[q];
        }
        __syncthreads();
        xh = fxs;
        xrow = KD;
    }
    constexpr int W16 = 16 * K, NW = 8 * K, RING = 256 * K;
    const int r0 = (lane & 3) * 2, c0 = lane >> 2;
    // lane's first window starts at ring bit s (unwrapped, positive); the lane needs words iF..iF+3
    const int s = (8 * lane + 1) * K - 16 + RING;
    const int iF = s >> 5;
    int off[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) off[j] = s + j * K - 32 * iF;
    constexpr int NL = lane_words(K);   // 2 for K=4, 3 for K=6 (<= 4 for K <= 8)
    static_assert(NL >= 1 && NL <= 4, "lane word count");
    int widx[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) widx[q] = (iF + (q < NL ? q : 0)) % NW;

    float acc[M][2];
#pragma unroll
    for (int t = 0; t < M; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; }

    // U tiles per step: every tile's words are requested before any is decoded, so U loads are in flight per wave
    // (the one-ahead form left the waves latency-bound: ~150 GB/s on the mid-size dense matrices)
    if constexpr (FUSE == 3) {
        // dense prescale in the loop (STRATA_EXL3_DENSE_PRE=1, opt-in): iteration c is k chunk c (tile 8c + wave, the
        // same tile per wave as the plain loop); the block builds H128(f16(x) * suh) * scale of chunk c + 1 for its rows
        // into the other half of an LDS double buffer while it multiplies chunk c (dense_prescale_kernel's formula)
        __shared__ float xb[2][M][128];
        const int NC = a.ki / 8;
        auto build = [&](int c, int bf) {
            for (int t = wave; t < rows; t += kWaves) {
                const float* xr0 = a.fx + (size_t) t * a.fx_row + c * 128;
                const uint16_t* su = a.fsuh_m + c * 128;
                float v[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) v[q] = half_round(xr0[lane + 32 * q]) * h16f(su[lane + 32 * q]);
                fwht128_lanes_g(v, lane);
#pragma unroll
                for (int q = 0; q < 4; ++q) xb[bf][t][lane + 32 * q] = v[q];
            }
        };
        build(0, 0);
        __syncthreads();
        for (int c = 0; c < NC; ++c) {
            const int tk = c * 8 + wave;
            const uint32_t* p32 = (const uint32_t*) (trellis + ((size_t) tk * a.nj + tn) * W16);
            uint32_t wq[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) wq[q] = q < NL ? p32[widx[q]] : 0u;
            if (c + 1 < NC) build(c + 1, (c + 1) & 1);
            const uint64_t hi = ((uint64_t) wq[0] << 32) | wq[1], lo = ((uint64_t) wq[2] << 32) | wq[3];
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; j += 2) decode_pair<CB>(window_at(hi, lo, off[j]), window_at(hi, lo, off[j + 1]), v[j], v[j + 1]);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                if (t < rows) {
                    const float* xr = &xb[c & 1][t][wave * 16 + r0];
                    const float x0 = xr[0], x1 = xr[1], x8 = xr[8], x9 = xr[9];
                    acc[t][0] += v[0] * x0 + v[1] * x1 + v[2] * x8 + v[3] * x9;
                    acc[t][1] += v[4] * x0 + v[5] * x1 + v[6] * x8 + v[7] * x9;
                }
            }
            __syncthreads();
        }
    } else {
    constexpr int U = EXL3_GEMV_U;
    for (int tk0 = wave; tk0 < a.ki; tk0 += kWaves * U) {
        uint32_t wv[U][4];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int tk = tk0 + u * kWaves;
            const uint32_t* p32 = (const uint32_t*) (trellis + ((size_t) tk * a.nj + tn) * W16);
#pragma unroll
            for (int q = 0; q < 4; ++q) wv[u][q] = (q < NL && tk < a.ki) ? p32[widx[q]] : 0u;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int tk = tk0 + u * kWaves;
            if (tk >= a.ki) break;
            const uint64_t hi = ((uint64_t) wv[u][0] << 32) | wv[u][1], lo = ((uint64_t) wv[u][2] << 32) | wv[u][3];
            const int base = tk * 16 + r0;
#if defined(STRATA_USE_HIP)
            if constexpr (X16 && CB == 2) {
                // STRATA_EXL3_X16: the rotated activations as fp16 (ExLlamaV3's GEMV input form, our prompt path's too),
                // two exact fp16 products a v_dot2_f32_f16 with f32 accumulation
                half2_t h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) h[j] = decode_pair_mul1_h2(window_at(hi, lo, off[2 * j]), window_at(hi, lo, off[2 * j + 1]));
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    if (t < rows) {
                        const float* xr = xh + (size_t) t * xrow + base;
                        const float2 xa = *(const float2*) xr, xb = *(const float2*) (xr + 8);
                        const half2_t x01 = half2_t{(_Float16) xa.x, (_Float16) xa.y}, x89 = half2_t{(_Float16) xb.x, (_Float16) xb.y};
                        acc[t][0] = __builtin_amdgcn_fdot2(h[0], x01, acc[t][0], false);
                        acc[t][0] = __builtin_amdgcn_fdot2(h[1], x89, acc[t][0], false);
                        acc[t][1] = __builtin_amdgcn_fdot2(h[2], x01, acc[t][1], false);
                        acc[t][1] = __builtin_amdgcn_fdot2(h[3], x89, acc[t][1], false);
                    }
                }
                continue;
            }
#endif
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; j += 2) decode_pair<CB>(window_at(hi, lo, off[j]), window_at(hi, lo, off[j + 1]), v[j], v[j + 1]);
#pragma unroll
            for (int t = 0; t < M; ++t) {
                if (t < rows) {
                    const float* xr = xh + (size_t) t * xrow + base;
                    // (base and the row strides are even: two 8-byte loads instead of four 4-byte ones, same values)
                    const float2 xa = *(const float2*) xr, xb = *(const float2*) (xr + 8);
                    const float x0 = xa.x, x1 = xa.y, x8 = xb.x, x9 = xb.y;
                    acc[t][0] += v[0] * x0 + v[1] * x1 + v[2] * x8 + v[3] * x9;
                    acc[t][1] += v[4] * x0 + v[5] * x1 + v[6] * x8 + v[7] * x9;
                }
            }
        }
    }
    }
    // lanes sharing c0 (lane>>2) differ in lane&3: reduce over xor 1, 2
#pragma unroll
    for (int t = 0; t < M; ++t)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            acc[t][c] += EXL3_SHFL_XOR(acc[t][c], 1);
            acc[t][c] += EXL3_SHFL_XOR(acc[t][c], 2);
        }
    __shared__ float red[kWaves][M][16];
    if ((lane & 3) == 0) {
#pragma unroll
        for (int t = 0; t < M; ++t) { red[wave][t][c0] = acc[t][0]; red[wave][t][c0 + 8] = acc[t][1]; }
    }
    __syncthreads();
    if (threadIdx.x < 16 * M) {
        const int t = threadIdx.x / 16, c = threadIdx.x % 16;
        if (t < rows) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) sum += red[w][t][c];
            z[(size_t) t * a.z_row + tn * 16 + c] = sum;
        }
    }
}

// normalized 128-point Hadamard of 128 floats held one per thread in `x` (shared), result in place
__device__ __forceinline__ void had128_shared(float* x) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int h = 1; h < 128; h <<= 1) {
        __syncthreads();
        float a = 0.f, b = 0.f; int i = 0;
        if (tid < 64) { i = (tid / h) * (2 * h) + (tid % h); a = x[i]; b = x[i + h]; }
        __syncthreads();
        if (tid < 64) { x[i] = a + b; x[i + h] = a - b; }
    }
    __syncthreads();
}
constexpr float kHadScale = 0.08838834764831844055f;   // 1/sqrt(128)

// ---- dense: xh[r] = H(f16(x[r]) * suh), one block per (128-block, row), 128 threads
__global__ void dense_prescale_kernel(const float* x, long x_row, const uint16_t* suh, float* xh, long xh_row) {
    __shared__ float s[128];
    const int i = blockIdx.x * 128 + threadIdx.x, r = blockIdx.y;
    s[threadIdx.x] = half_round(x[(size_t) r * x_row + i]) * h16(suh[i]);
    had128_shared(s);
    xh[(size_t) r * xh_row + i] = s[threadIdx.x] * kHadScale;
}
// ---- dense: y[r] = H(z[r]) * svh
__global__ void dense_postscale_kernel(const float* z, long z_row, const uint16_t* svh, float* y, long y_row) {
    __shared__ float s[128];
    const int i = blockIdx.x * 128 + threadIdx.x, r = blockIdx.y;
    s[threadIdx.x] = z[(size_t) r * z_row + i];
    had128_shared(s);
    y[(size_t) r * y_row + i] = s[threadIdx.x] * kHadScale * h16(svh[i]);
}

// ---- verify-window grouped experts: entry e of group g (grp_start[g] <= e < grp_start[g+1]) -> blob grp_ptr[g]
__global__ void expand_groups_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                                     int cap_entries, const uint8_t** blobs, int* d_n) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    const int ng = *n_groups;
    const int total = ng > 0 ? grp_start[ng] : 0;
    if (e == 0) *d_n = total < cap_entries ? total : cap_entries;
    if (e >= cap_entries) return;
    if (e >= total) { blobs[e] = nullptr; return; }
    int lo = 0, hi = ng - 1;   // last g with grp_start[g] <= e
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (grp_start[mid] <= e) lo = mid; else hi = mid - 1; }
    blobs[e] = (const uint8_t*) grp_ptr[lo];
}

__global__ void embed_bf16_gather_kernel(const uint16_t* table, const int32_t* tok, int n, float* out) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t f = (uint32_t) table[(size_t) tok[t] * n + i] << 16;
    float v; memcpy(&v, &f, 4);
    out[(size_t) t * n + i] = v;
}

// ---- experts.  Route r: blob = blobs[r] (null -> skipped), input row tok[r] (or 0), output row dst[r]
// (or r).  Workspace per route: xh_gu[2][H], z_gu[2][FF], xh_d[FF], z_d[H].
struct MoeArgs {
    const uint8_t* const* blobs;
    core::Exl3ExpertDesc d;
    const float* x; long x_row;
    const int32_t* tok; const int32_t* dst;
    float* out; long out_row;
    float* xh_gu; float* z_gu; float* xh_d; float* z_d;
    const int* d_n;
    // direct mode (blobs == nullptr): one expert given as plain device matrices (the shared expert)
    const uint16_t* suh[3]; const uint16_t* svh[3];
};
// role 0 gate, 1 up, 2 down
__device__ __forceinline__ const uint16_t* moe_suh(const MoeArgs& a, const uint8_t* b, int role) {
    if (a.blobs == nullptr) return a.suh[role];
    return (const uint16_t*) (b + (role == 0 ? a.d.gate.suh_off : role == 1 ? a.d.up.suh_off : a.d.down.suh_off));
}
__device__ __forceinline__ const uint16_t* moe_svh(const MoeArgs& a, const uint8_t* b, int role) {
    if (a.blobs == nullptr) return a.svh[role];
    return (const uint16_t*) (b + (role == 0 ? a.d.gate.svh_off : role == 1 ? a.d.up.svh_off : a.d.down.svh_off));
}
__device__ __forceinline__ bool moe_route(const MoeArgs& a, int r, const uint8_t*& b) {
    if (a.d_n != nullptr && r >= *a.d_n) return false;
    b = a.blobs ? a.blobs[r] : nullptr;
    return a.blobs == nullptr || b != nullptr;
}

__global__ void moe_prescale_gu_kernel(MoeArgs a) {
    const int r = blockIdx.x, blk = blockIdx.y, role = blockIdx.z;
    const uint8_t* b;
    if (!moe_route(a, r, b)) return;
    const int H = a.d.gate.ki * 16;
    const int tok = a.tok ? a.tok[r] : r;
    const uint16_t* suh = moe_suh(a, b, role);
    __shared__ float s[128];
    const int i = blk * 128 + threadIdx.x;
    s[threadIdx.x] = half_round(a.x[(size_t) tok * a.x_row + i]) * h16(suh[i]);
    had128_shared(s);
    a.xh_gu[((size_t) r * 2 + role) * H + i] = s[threadIdx.x] * kHadScale;
}

// gate/up post (H, *svh) -> h = silu(g)*u -> f16 -> *suh_down -> H  (one block per FF 128-block)
__global__ void moe_mid_kernel(MoeArgs a) {
    const int r = blockIdx.x, blk = blockIdx.y;
    const uint8_t* b;
    if (!moe_route(a, r, b)) return;
    const int FF = a.d.gate.nj * 16;
    const int i = blk * 128 + threadIdx.x;
    __shared__ float g[128], u[128];
    g[threadIdx.x] = a.z_gu[((size_t) r * 2 + 0) * FF + i];
    u[threadIdx.x] = a.z_gu[((size_t) r * 2 + 1) * FF + i];
    had128_shared(g);
    had128_shared(u);
    const float gv = g[threadIdx.x] * kHadScale * h16(moe_svh(a, b, 0)[i]);
    const float uv = u[threadIdx.x] * kHadScale * h16(moe_svh(a, b, 1)[i]);
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    __syncthreads();
    g[threadIdx.x] = half_round(h) * h16(moe_suh(a, b, 2)[i]);
    had128_shared(g);
    a.xh_d[(size_t) r * FF + i] = g[threadIdx.x] * kHadScale;
}

__global__ void moe_post_down_kernel(MoeArgs a) {
    const int r = blockIdx.x, blk = blockIdx.y;
    const uint8_t* b;
    if (!moe_route(a, r, b)) return;
    const int H = a.d.down.nj * 16;
    const int i = blk * 128 + threadIdx.x;
    __shared__ float s[128];
    s[threadIdx.x] = a.z_d[(size_t) r * H + i];
    had128_shared(s);
    const int dst = a.dst ? a.dst[r] : r;
    a.out[(size_t) dst * a.out_row + i] = s[threadIdx.x] * kHadScale * h16(moe_svh(a, b, 2)[i]);
}

__global__ void slot_blobs_kernel(const uint8_t* base, uint64_t stride, const int32_t* slots, int n,
                                  const int* d_n, const uint8_t** out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const bool live = d_n == nullptr || r < *d_n;
    const int32_t s = slots[r];
    out[r] = (live && s >= 0) ? base + (uint64_t) s * stride : nullptr;
}

template <int K, int CB>
void launch_gemv_k(const GemvArgs& a, int jobs, int roles, int M, cudaStream_t st) {
    const dim3 grid((unsigned) (jobs * a.nj), (unsigned) roles);
#if defined(STRATA_USE_HIP)
    // STRATA_EXL3_X16=1 (opt-in, research): multi-row windows with fp16 activations and dot2 (see the kernel)
    static const bool x16 = [] { const char* v = std::getenv("STRATA_EXL3_X16"); return v && v[0] == '1'; }();
    if (x16 && CB == 2 && M > 1) {
        switch (M) {
        case 2: gemv_tiles_kernel<K, CB, 2, 0, true><<<grid, kThreads, 0, st>>>(a); break;
        case 3: case 4: gemv_tiles_kernel<K, CB, 4, 0, true><<<grid, kThreads, 0, st>>>(a); break;
        default: gemv_tiles_kernel<K, CB, 8, 0, true><<<grid, kThreads, 0, st>>>(a); break;
        }
        return;
    }
#endif
    switch (M) {
    case 1: gemv_tiles_kernel<K, CB, 1><<<grid, kThreads, 0, st>>>(a); break;
    case 2: gemv_tiles_kernel<K, CB, 2><<<grid, kThreads, 0, st>>>(a); break;
    case 3: case 4: gemv_tiles_kernel<K, CB, 4><<<grid, kThreads, 0, st>>>(a); break;
    default: gemv_tiles_kernel<K, CB, 8><<<grid, kThreads, 0, st>>>(a); break;
    }
}
// grouped decode, down projection + its post step in one launch (STRATA_EXL3_DOWN_POST=1, opt-in): one block per
// (group, 128 output columns); wave w owns tile column 8c + w and walks every k tile (no split-K reduce), the block
// then holds 128 columns of each row, so H128 * svh and the write to the row's destination (moe_post_down_kernel's
// formula) happen in place.  f32 sums over the same terms in another order (one wave instead of 8 partial sums).
struct DownPostArgs {
    const unsigned long long* grp_ptr; const int32_t* gstart; const int* n_groups;
    const float* xh;        // [entry][FF]
    const int32_t* dst;     // per entry
    float* out; long out_row;
    uint64_t toff, svh_off;
    int ki, nj;
};
template <int K, int CB, int M>
__global__ void __launch_bounds__(kThreads) down_post_kernel(DownPostArgs a) {
    const int job = blockIdx.x, c = blockIdx.y;
    if (job >= *a.n_groups) return;
    const uint8_t* b = (const uint8_t*) a.grp_ptr[job];
    if (b == nullptr) return;
    const int ebase = a.gstart[job];
    const int cnt = a.gstart[job + 1] - ebase;
    const int rows = cnt < M ? cnt : M;
    if (rows <= 0) return;
    const uint16_t* trellis = (const uint16_t*) (b + a.toff);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, tn = c * 8 + wave;
    constexpr int W16 = 16 * K, NW = 8 * K, RING = 256 * K;
    const int r0 = (lane & 3) * 2, c0 = lane >> 2;
    const int s0 = (8 * lane + 1) * K - 16 + RING, iF = s0 >> 5;
    int off[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) off[j] = s0 + j * K - 32 * iF;
    constexpr int NL = lane_words(K);
    int widx[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) widx[q] = (iF + (q < NL ? q : 0)) % NW;
    float acc[M][2];
#pragma unroll
    for (int t = 0; t < M; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; }
    const int FF = a.ki * 16;
    for (int tk = 0; tk < a.ki; ++tk) {
        const uint32_t* p32 = (const uint32_t*) (trellis + ((size_t) tk * a.nj + tn) * W16);
        uint32_t wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[q] = q < NL ? p32[widx[q]] : 0u;
        const uint64_t hi = ((uint64_t) wv[0] << 32) | wv[1], lo = ((uint64_t) wv[2] << 32) | wv[3];
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j += 2) decode_pair<CB>(window_at(hi, lo, off[j]), window_at(hi, lo, off[j + 1]), v[j], v[j + 1]);
        const int base = tk * 16 + r0;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            if (t < rows) {
                const float* xr = a.xh + (size_t) (ebase + t) * FF + base;
                const float x0 = xr[0], x1 = xr[1], x8 = xr[8], x9 = xr[9];
                acc[t][0] += v[0] * x0 + v[1] * x1 + v[2] * x8 + v[3] * x9;
                acc[t][1] += v[4] * x0 + v[5] * x1 + v[6] * x8 + v[7] * x9;
            }
        }
    }
    __shared__ float zs[M][128];
#pragma unroll
    for (int t = 0; t < M; ++t)
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            acc[t][k] += EXL3_SHFL_XOR(acc[t][k], 1);
            acc[t][k] += EXL3_SHFL_XOR(acc[t][k], 2);
        }
    if ((lane & 3) == 0) {
#pragma unroll
        for (int t = 0; t < M; ++t) { zs[t][wave * 16 + c0] = acc[t][0]; zs[t][wave * 16 + c0 + 8] = acc[t][1]; }
    }
    __syncthreads();
    const uint16_t* svh = (const uint16_t*) (b + a.svh_off) + c * 128;
    for (int t = wave; t < rows; t += kWaves) {
        float y[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) y[q] = zs[t][lane + 32 * q];
        fwht128_lanes_g(y, lane);
        float* o = a.out + (size_t) a.dst[ebase + t] * a.out_row + c * 128;
#pragma unroll
        for (int q = 0; q < 4; ++q) o[lane + 32 * q] = y[q] * h16f(svh[lane + 32 * q]);
    }
}
// grouped decode, gate/up + the mid step in one launch (STRATA_EXL3_GU_MID=1, opt-in): one block of 16 waves per
// (group, 128 FF columns); waves 0-7 the gate tiles 8c..8c+7, waves 8-15 the up tiles, each over every k tile; the
// block then holds both halves of the chunk and writes xh_d = H(f16(silu(H(g)*svg) * H(u)*svu) * suh_d) (moe_mid_kernel's
// formula) for its 128 columns.
struct GuMidArgs {
    const unsigned long long* grp_ptr; const int32_t* gstart; const int* n_groups;
    const float* xh;        // [entry][2][H] (the prescale's rows)
    float* xh_d;            // [entry][FF]
    uint64_t toff[2], svh_off[2], suh_d_off;
    int ki, nj;
};
template <int K, int CB, int M>
__global__ void __launch_bounds__(512) gu_mid_kernel(GuMidArgs a) {
    const int job = blockIdx.x, c = blockIdx.y;
    if (job >= *a.n_groups) return;
    const uint8_t* b = (const uint8_t*) a.grp_ptr[job];
    if (b == nullptr) return;
    const int ebase = a.gstart[job];
    const int cnt = a.gstart[job + 1] - ebase;
    const int rows = cnt < M ? cnt : M;
    if (rows <= 0) return;
    const int wv16 = threadIdx.x >> 5, lane = threadIdx.x & 31, role = wv16 >> 3, w = wv16 & 7, tn = c * 8 + w;
    const uint16_t* trellis = (const uint16_t*) (b + a.toff[role]);
    constexpr int W16 = 16 * K, NW = 8 * K, RING = 256 * K;
    const int r0 = (lane & 3) * 2, c0 = lane >> 2;
    const int s0 = (8 * lane + 1) * K - 16 + RING, iF = s0 >> 5;
    int off[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) off[j] = s0 + j * K - 32 * iF;
    constexpr int NL = lane_words(K);
    int widx[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) widx[q] = (iF + (q < NL ? q : 0)) % NW;
    float acc[M][2];
#pragma unroll
    for (int t = 0; t < M; ++t) { acc[t][0] = 0.f; acc[t][1] = 0.f; }
    const int H = a.ki * 16, FF = a.nj * 16;
    for (int tk = 0; tk < a.ki; ++tk) {
        const uint32_t* p32 = (const uint32_t*) (trellis + ((size_t) tk * a.nj + tn) * W16);
        uint32_t wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[q] = q < NL ? p32[widx[q]] : 0u;
        const uint64_t hi = ((uint64_t) wv[0] << 32) | wv[1], lo = ((uint64_t) wv[2] << 32) | wv[3];
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j += 2) decode_pair<CB>(window_at(hi, lo, off[j]), window_at(hi, lo, off[j + 1]), v[j], v[j + 1]);
        const int base = tk * 16 + r0;
#pragma unroll
        for (int t = 0; t < M; ++t) {
            if (t < rows) {
                const float* xr = a.xh + ((size_t) (ebase + t) * 2 + role) * H + base;
                const float x0 = xr[0], x1 = xr[1], x8 = xr[8], x9 = xr[9];
                acc[t][0] += v[0] * x0 + v[1] * x1 + v[2] * x8 + v[3] * x9;
                acc[t][1] += v[4] * x0 + v[5] * x1 + v[6] * x8 + v[7] * x9;
            }
        }
    }
    __shared__ float zs[2][M][128];
#pragma unroll
    for (int t = 0; t < M; ++t)
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            acc[t][k] += EXL3_SHFL_XOR(acc[t][k], 1);
            acc[t][k] += EXL3_SHFL_XOR(acc[t][k], 2);
        }
    if ((lane & 3) == 0) {
#pragma unroll
        for (int t = 0; t < M; ++t) { zs[role][t][w * 16 + c0] = acc[t][0]; zs[role][t][w * 16 + c0 + 8] = acc[t][1]; }
    }
    __syncthreads();
    const uint16_t* svg = (const uint16_t*) (b + a.svh_off[0]) + c * 128;
    const uint16_t* svu = (const uint16_t*) (b + a.svh_off[1]) + c * 128;
    const uint16_t* sud = (const uint16_t*) (b + a.suh_d_off) + c * 128;
    for (int t = wv16; t < rows; t += 16) {
        float g[4], u[4], d[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) { g[q] = zs[0][t][lane + 32 * q]; u[q] = zs[1][t][lane + 32 * q]; }
        fwht128_lanes_g(g, lane);
        fwht128_lanes_g(u, lane);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float gv = g[q] * h16f(svg[lane + 32 * q]), uv = u[q] * h16f(svu[lane + 32 * q]);
            d[q] = half_round((gv / (1.0f + expf(-gv))) * uv) * h16f(sud[lane + 32 * q]);
        }
        fwht128_lanes_g(d, lane);
        float* o = a.xh_d + (size_t) (ebase + t) * FF + c * 128;
#pragma unroll
        for (int q = 0; q < 4; ++q) o[lane + 32 * q] = d[q];
    }
}
template <int K>
void launch_gu_mid_k(const GuMidArgs& a, int cap, int M, int FF, cudaStream_t st) {
    const dim3 grid((unsigned) cap, (unsigned) (FF / 128));
    switch (M) {
    case 1: gu_mid_kernel<K, 2, 1><<<grid, 512, 0, st>>>(a); break;
    case 2: gu_mid_kernel<K, 2, 2><<<grid, 512, 0, st>>>(a); break;
    case 3: case 4: gu_mid_kernel<K, 2, 4><<<grid, 512, 0, st>>>(a); break;
    default: gu_mid_kernel<K, 2, 8><<<grid, 512, 0, st>>>(a); break;
    }
}
bool launch_gu_mid(int bits, const GuMidArgs& a, int cap, int M, int FF, cudaStream_t st) {
    switch (bits) {
    case 2: launch_gu_mid_k<2>(a, cap, M, FF, st); return true;
    case 3: launch_gu_mid_k<3>(a, cap, M, FF, st); return true;
    case 4: launch_gu_mid_k<4>(a, cap, M, FF, st); return true;
    case 5: launch_gu_mid_k<5>(a, cap, M, FF, st); return true;
    case 6: launch_gu_mid_k<6>(a, cap, M, FF, st); return true;
    default: return false;
    }
}
template <int K>
void launch_down_post_k(const DownPostArgs& a, int cap, int M, int H, cudaStream_t st) {
    const dim3 grid((unsigned) cap, (unsigned) (H / 128));
    switch (M) {
    case 1: down_post_kernel<K, 2, 1><<<grid, kThreads, 0, st>>>(a); break;
    case 2: down_post_kernel<K, 2, 2><<<grid, kThreads, 0, st>>>(a); break;
    case 3: case 4: down_post_kernel<K, 2, 4><<<grid, kThreads, 0, st>>>(a); break;
    default: down_post_kernel<K, 2, 8><<<grid, kThreads, 0, st>>>(a); break;
    }
}
bool launch_down_post(int bits, const DownPostArgs& a, int cap, int M, int H, cudaStream_t st) {
    switch (bits) {
    case 2: launch_down_post_k<2>(a, cap, M, H, st); return true;
    case 3: launch_down_post_k<3>(a, cap, M, H, st); return true;
    case 4: launch_down_post_k<4>(a, cap, M, H, st); return true;
    case 5: launch_down_post_k<5>(a, cap, M, H, st); return true;
    case 6: launch_down_post_k<6>(a, cap, M, H, st); return true;
    default: return false;
    }
}
template <int K, int CB, int FUSE>
void launch_gemv_fused_k(const GemvArgs& a, int jobs, int roles, int M, size_t lds, cudaStream_t st) {
    const dim3 grid((unsigned) (jobs * a.nj), (unsigned) roles);
    switch (M) {
    case 1: gemv_tiles_kernel<K, CB, 1, FUSE><<<grid, kThreads, lds, st>>>(a); break;
    case 2: gemv_tiles_kernel<K, CB, 2, FUSE><<<grid, kThreads, lds, st>>>(a); break;
    case 3: case 4: gemv_tiles_kernel<K, CB, 4, FUSE><<<grid, kThreads, lds, st>>>(a); break;
    default: gemv_tiles_kernel<K, CB, 8, FUSE><<<grid, kThreads, lds, st>>>(a); break;
    }
}
template <int FUSE>
bool launch_gemv_fused(int bits, int cb, const GemvArgs& a, int jobs, int roles, int M, size_t lds, cudaStream_t st) {
    if (cb != 2) return false;   // the mul1 codebook only (the model's experts); others keep the unfused kernels
    switch (bits) {
    case 2: launch_gemv_fused_k<2, 2, FUSE>(a, jobs, roles, M, lds, st); return true;
    case 3: launch_gemv_fused_k<3, 2, FUSE>(a, jobs, roles, M, lds, st); return true;
    case 4: launch_gemv_fused_k<4, 2, FUSE>(a, jobs, roles, M, lds, st); return true;
    case 5: launch_gemv_fused_k<5, 2, FUSE>(a, jobs, roles, M, lds, st); return true;
    case 6: launch_gemv_fused_k<6, 2, FUSE>(a, jobs, roles, M, lds, st); return true;
    default: return false;
    }
}
template <int CB>
void launch_gemv_cb(int bits, const GemvArgs& a, int jobs, int roles, int M, cudaStream_t st) {
    switch (bits) {
    case 2: launch_gemv_k<2, CB>(a, jobs, roles, M, st); break;
    case 3: launch_gemv_k<3, CB>(a, jobs, roles, M, st); break;
    case 4: launch_gemv_k<4, CB>(a, jobs, roles, M, st); break;
    case 5: launch_gemv_k<5, CB>(a, jobs, roles, M, st); break;
    case 6: launch_gemv_k<6, CB>(a, jobs, roles, M, st); break;
    case 7: launch_gemv_k<7, CB>(a, jobs, roles, M, st); break;
    case 8: launch_gemv_k<8, CB>(a, jobs, roles, M, st); break;
    default: throw std::runtime_error("exl3 fused gemv: unsupported bitrate " + std::to_string(bits));
    }
}
// rows > 8 run in chunks of 8 (caller layout is row-strided)
void launch_gemv(int bits, int cb, int frac, GemvArgs a, int jobs, int roles, cudaStream_t st) {
    if (frac != 0) throw std::runtime_error("exl3 fused gemv: half-integer bitrates are not supported here");
    const int total = a.rows;
    for (int r0 = 0; r0 < total; r0 += 8) {
        GemvArgs c = a;
        c.rows = total - r0 < 8 ? total - r0 : 8;
        c.xh = a.xh + (size_t) r0 * a.xh_row;
        c.z = a.z + (size_t) r0 * a.z_row;
        if (cb == 2) launch_gemv_cb<2>(bits, c, jobs, roles, c.rows, st);
        else if (cb == 1) launch_gemv_cb<1>(bits, c, jobs, roles, c.rows, st);
        else launch_gemv_cb<0>(bits, c, jobs, roles, c.rows, st);
    }
}

}  // namespace

bool exl3_smallm_gemv(const float* xh, long xh_row, int rows, const Exl3Mat& m, float* z, long z_row, cudaStream_t st);
bool exl3_smallm_eligible(const Exl3Mat& m, int rows);

bool exl3_fused_supported(const Exl3Mat& m) {
    return m.frac == 0 && m.bits >= 2 && m.bits <= 8 && m.cb >= 0 && m.cb <= 2 && m.ki % 8 == 0 &&
           m.nj % 8 == 0 && ((uintptr_t) m.trellis & 3) == 0;
}

void exl3_gemv_fused_f32(const float* x, const Exl3Mat& m, float* y, float* xh_scratch, float* z_scratch,
                         void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    const int k = m.in(), n = m.out();
    dense_prescale_kernel<<<dim3(k / 128, 1), 128, 0, st>>>(x, k, m.suh, xh_scratch, k);
    GemvArgs a;
    a.trellis[0] = m.trellis; a.xh = xh_scratch; a.z = z_scratch;
    a.xh_row = k; a.z_row = n; a.ki = m.ki; a.nj = m.nj; a.rows = 1;
    launch_gemv(m.bits, m.cb, m.frac, a, 1, 1, st);
    dense_postscale_kernel<<<dim3(n / 128, 1), 128, 0, st>>>(z_scratch, n, m.svh, y, n);
}

template <int K>
void launch_dense_pre_k(const GemvArgs& a, int M, cudaStream_t st) {
    const dim3 grid((unsigned) a.nj, 1u);
    switch (M) {
    case 1: gemv_tiles_kernel<K, 2, 1, 3><<<grid, kThreads, 0, st>>>(a); break;
    case 2: gemv_tiles_kernel<K, 2, 2, 3><<<grid, kThreads, 0, st>>>(a); break;
    case 3: case 4: gemv_tiles_kernel<K, 2, 4, 3><<<grid, kThreads, 0, st>>>(a); break;
    default: gemv_tiles_kernel<K, 2, 8, 3><<<grid, kThreads, 0, st>>>(a); break;
    }
}
bool launch_dense_pre(const Exl3Mat& m, const float* x, long x_row, int rows, float* z, cudaStream_t st) {
    static const bool on = [] { const char* v = std::getenv("STRATA_EXL3_DENSE_PRE"); return v && v[0] == '1'; }();   // opt-in: measured slower on wide outputs (P8: lm_head 0.905 -> 1.19 ms, qkv 0.040 -> 0.056)
    if (!on || rows < 1 || rows > 8 || m.cb != 2 || m.frac != 0 || m.ki % 8 != 0 || EXL3_GEMV_U != 1 ||
        m.layout != Exl3TrellisLayout::Native) return false;
    GemvArgs a;
    a.trellis[0] = m.trellis; a.z = z; a.z_row = m.out(); a.ki = m.ki; a.nj = m.nj; a.rows = rows;
    a.fx = x; a.fx_row = x_row; a.fsuh_m = m.suh;
    switch (m.bits) {
    case 2: launch_dense_pre_k<2>(a, rows, st); return true;
    case 3: launch_dense_pre_k<3>(a, rows, st); return true;
    case 4: launch_dense_pre_k<4>(a, rows, st); return true;
    case 5: launch_dense_pre_k<5>(a, rows, st); return true;
    case 6: launch_dense_pre_k<6>(a, rows, st); return true;
    default: return false;
    }
}
void exl3_gemv_fused_rows_f32(const float* x, long x_row, int rows, const Exl3Mat& m, float* y, long y_row,
                              float* xh_scratch, float* z_scratch, void* stream) {
    if (rows <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    const int k = m.in(), n = m.out();
    // the GEMV path with the prescale inside (one kernel less); small-M WMMA keeps the separate prescale
    if (!exl3_smallm_eligible(m, rows) && launch_dense_pre(m, x, x_row, rows, z_scratch, st)) {
        dense_postscale_kernel<<<dim3(n / 128, rows), 128, 0, st>>>(z_scratch, n, m.svh, y, y_row);
        return;
    }
    dense_prescale_kernel<<<dim3(k / 128, rows), 128, 0, st>>>(x, x_row, m.suh, xh_scratch, k);
    if (!exl3_smallm_gemv(xh_scratch, k, rows, m, z_scratch, n, st)) {
    GemvArgs a;
    a.trellis[0] = m.trellis; a.xh = xh_scratch; a.z = z_scratch;
    a.xh_row = k; a.z_row = n; a.ki = m.ki; a.nj = m.nj; a.rows = rows;
    launch_gemv(m.bits, m.cb, m.frac, a, 1, 1, st);
    }
    dense_postscale_kernel<<<dim3(n / 128, rows), 128, 0, st>>>(z_scratch, n, m.svh, y, y_row);
}

void exl3_embed_bf16_gather(const uint16_t* table, const int32_t* d_tok, int tokens, int n, float* out, void* stream) {
    if (tokens <= 0) return;
    embed_bf16_gather_kernel<<<dim3((n + 255) / 256, tokens), 256, 0, (cudaStream_t) stream>>>(table, d_tok, n, out);
}

uint64_t exl3_moe_scratch_bytes(const core::Exl3ExpertDesc& d, int routes) {
    const uint64_t H = (uint64_t) d.gate.in(), FF = (uint64_t) d.gate.out();
    return (uint64_t) routes * (2 * H + 2 * FF + FF + H) * sizeof(float) + (uint64_t) routes * sizeof(void*) + 256;
}

namespace {
// shared body: blob-table mode (m.blobs != nullptr) or direct mode (one expert, explicit matrices)
bool moe_rows_impl(MoeArgs m, const uint16_t* const* direct_trellis, int routes, void* scratch, cudaStream_t st) {
    const core::Exl3ExpertDesc& d = m.d;
    const int H = d.gate.in(), FF = d.gate.out();
    if (!d.valid || H % 128 || FF % 128 || d.up.in() != H || d.up.out() != FF || d.down.in() != FF ||
        d.down.out() != H || d.gate.bits != d.up.bits || d.gate.cb != d.up.cb || d.gate.frac || d.up.frac ||
        d.down.frac || ((d.gate.trellis_off | d.up.trellis_off | d.down.trellis_off) & 3))
        return false;
    float* f = (float*) scratch;
    m.xh_gu = f; f += (size_t) routes * 2 * H;
    m.z_gu = f; f += (size_t) routes * 2 * FF;
    m.xh_d = f; f += (size_t) routes * FF;
    m.z_d = f;
    moe_prescale_gu_kernel<<<dim3(routes, H / 128, 2), 128, 0, st>>>(m);
    // direct matrices (the shared expert): every route reads the SAME weights, so the routes are the rows of one
    // M-row GEMV job (each tile decoded once for all rows) instead of one job per route reading the matrices again.
    // Per row the same tile order and reduction; STRATA_EXL3_SHARED_ROWS=0 keeps one job per route.
    static const bool rows_env = [] { const char* v = std::getenv("STRATA_EXL3_SHARED_ROWS"); return !(v && v[0] == '0'); }();
    const bool as_rows = direct_trellis != nullptr && routes > 1 && m.d_n == nullptr && rows_env;
    const int jobs = as_rows ? 1 : routes;
    GemvArgs g;
    g.blobs = m.blobs; g.toff[0] = d.gate.trellis_off; g.toff[1] = d.up.trellis_off;
    if (direct_trellis) { g.trellis[0] = direct_trellis[0]; g.trellis[1] = direct_trellis[1]; }
    g.xh = m.xh_gu; g.xh_job = 2L * H; g.xh_role = H; g.xh_row = as_rows ? 2L * H : H;
    g.z = m.z_gu; g.z_job = 2L * FF; g.z_role = FF; g.z_row = as_rows ? 2L * FF : FF;
    g.ki = d.gate.ki; g.nj = d.gate.nj; g.rows = as_rows ? routes : 1; g.d_n = m.d_n;
    launch_gemv(d.gate.bits, d.gate.cb, 0, g, jobs, 2, st);
    moe_mid_kernel<<<dim3(routes, FF / 128), 128, 0, st>>>(m);
    GemvArgs dn;
    dn.blobs = m.blobs; dn.toff[0] = d.down.trellis_off;
    if (direct_trellis) dn.trellis[0] = direct_trellis[2];
    dn.xh = m.xh_d; dn.xh_job = FF; dn.xh_row = FF;
    dn.z = m.z_d; dn.z_job = H; dn.z_row = H;
    dn.ki = d.down.ki; dn.nj = d.down.nj; dn.rows = as_rows ? routes : 1; dn.d_n = m.d_n;
    launch_gemv(d.down.bits, d.down.cb, 0, dn, jobs, 1, st);
    moe_post_down_kernel<<<dim3(routes, H / 128), 128, 0, st>>>(m);
    return cudaPeekAtLastError() == cudaSuccess;
}
core::Exl3RoleDesc role_of(const Exl3Mat& m) {
    core::Exl3RoleDesc r; r.ki = m.ki; r.nj = m.nj; r.bits = m.bits; r.frac = m.frac; r.cb = m.cb; return r;
}
}  // namespace

bool exl3_moe_rows_blobs(const uint8_t* const* d_blobs, const core::Exl3ExpertDesc& d, int routes,
                         const int* d_n, const float* x, long x_row, const int32_t* d_tok,
                         const int32_t* d_dst, float* out, long out_row, void* scratch, void* stream) {
    if (routes <= 0) return true;
    MoeArgs m{};
    m.blobs = d_blobs; m.d = d; m.x = x; m.x_row = x_row; m.tok = d_tok; m.dst = d_dst;
    m.out = out; m.out_row = out_row; m.d_n = d_n;
    return moe_rows_impl(m, nullptr, routes, scratch, (cudaStream_t) stream);
}

bool exl3_ffn_mats_fused(const Exl3Group& grp, const float* x, int tokens, float* out, void* scratch, void* stream) {
    if (tokens <= 0) return true;
    const Exl3Mat* mats[3] = {&grp.gate, &grp.up, &grp.down};
    for (const Exl3Mat* mm : mats) if (!exl3_fused_supported(*mm)) return false;
    MoeArgs m{};
    m.blobs = nullptr;
    m.d.gate = role_of(grp.gate); m.d.up = role_of(grp.up); m.d.down = role_of(grp.down); m.d.valid = true;
    m.x = x; m.x_row = grp.gate.in(); m.tok = nullptr; m.dst = nullptr;
    m.out = out; m.out_row = grp.down.out(); m.d_n = nullptr;
    for (int r = 0; r < 3; ++r) { m.suh[r] = mats[r]->suh; m.svh[r] = mats[r]->svh; }
    const uint16_t* tr[3] = {grp.gate.trellis, grp.up.trellis, grp.down.trellis};
    // `tokens` routes of the same expert, route r reads input row r and writes output row r
    return moe_rows_impl(m, tr, tokens, scratch, (cudaStream_t) stream);
}

bool exl3_moe_rows_slots(const uint8_t* cache_base, uint64_t slot_stride, const int32_t* d_slot, int routes,
                         const int* d_n, const core::Exl3ExpertDesc& d, const float* x, long x_row,
                         const int32_t* d_tok, const int32_t* d_dst, float* out, long out_row, void* scratch,
                         void* stream) {
    if (routes <= 0) return true;
    cudaStream_t st = (cudaStream_t) stream;
    // the blob table sits at the end of the scratch
    const int H = d.gate.in(), FF = d.gate.out();
    uint8_t* tail = (uint8_t*) scratch + (size_t) routes * (2 * H + 2 * FF + FF + H) * sizeof(float);
    tail = (uint8_t*) (((uintptr_t) tail + 15) & ~(uintptr_t) 15);
    const uint8_t** blobs = (const uint8_t**) tail;
    slot_blobs_kernel<<<(routes + 63) / 64, 64, 0, st>>>(cache_base, slot_stride, d_slot, routes, d_n, blobs);
    return exl3_moe_rows_blobs(blobs, d, routes, d_n, x, x_row, d_tok, d_dst, out, out_row, scratch, stream);
}

uint64_t exl3_moe_grouped_scratch_bytes(const core::Exl3ExpertDesc& d, int cap_entries) {
    return exl3_moe_scratch_bytes(d, cap_entries) + (uint64_t) cap_entries * sizeof(void*) + 64;
}

bool exl3_moe_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                      const int32_t* ent_dst, const int32_t* ent_tok, int cap_entries, const core::Exl3ExpertDesc& d,
                      const float* x, long x_row, float* out, long out_row, void* scratch, void* stream, int max_rows) {
    if (cap_entries <= 0) return true;
    cudaStream_t st = (cudaStream_t) stream;
    uint8_t* tail = (uint8_t*) scratch + exl3_moe_scratch_bytes(d, cap_entries);
    tail = (uint8_t*) (((uintptr_t) tail + 15) & ~(uintptr_t) 15);
    const uint8_t** blobs = (const uint8_t**) tail;
    int* d_n = (int*) (blobs + cap_entries);
    expand_groups_kernel<<<(cap_entries + 63) / 64, 64, 0, st>>>(grp_ptr, grp_start, n_groups, cap_entries, blobs, d_n);
    if (static const bool lg = std::getenv("STRATA_EXL3_GROUP_LOG") != nullptr; lg) {   // research: the shapes the windows ask for
        static int said = 0;
        if (said < 12) { ++said; std::fprintf(stderr, "strata exl3 grouped: cap_entries %d max_rows %d\n", cap_entries, max_rows); }
    }
    if (max_rows < 1 || max_rows > 8)   // per entry (a group may hold more rows than one pass takes)
        return exl3_moe_rows_blobs(blobs, d, cap_entries, d_n, x, x_row, ent_tok, ent_dst, out, out_row, scratch, stream);
    // grouped: the per-entry prescale / mid / post kernels, the three GEMVs once per GROUP over its rows
    const int H = d.gate.in(), FF = d.gate.out();
    if (!d.valid || H % 128 || FF % 128 || d.gate.frac || d.up.frac || d.down.frac || d.gate.bits != d.up.bits ||
        d.gate.cb != d.up.cb || ((d.gate.trellis_off | d.up.trellis_off | d.down.trellis_off) & 3))
        return false;
    MoeArgs m{};
    m.blobs = blobs; m.d = d; m.x = x; m.x_row = x_row; m.tok = ent_tok; m.dst = ent_dst;
    m.out = out; m.out_row = out_row; m.d_n = d_n;
    float* f = (float*) scratch;
    m.xh_gu = f; f += (size_t) cap_entries * 2 * H;
    m.z_gu = f; f += (size_t) cap_entries * 2 * FF;
    m.xh_d = f; f += (size_t) cap_entries * FF;
    m.z_d = f;
    // STRATA_EXL3_DEC_FUSE (opt-in, default 0 = off; 1 = both steps, 2 = down only): the prescale and mid steps run
    // inside the two GEMVs' blocks (LDS), so a layer's grouped experts are 4 launches (expand, gate/up, down, post) at
    // 1 and 5 at 2, against 6 unfused.  Same formulas as the standalone kernels, but built by the lane-shuffle FWHT,
    // not their shared-memory butterfly, so bit-identity is not claimed; the CPU-referenced parity is unchanged
    // (decode window 3.12e-5, grouped plan 3.56e-5; threshold 1e-4).  Guarded to the mul1 codebook, K 2..6 and
    // Mrows*max(H, FF)*4 <= 61440 B of LDS; measured slower (P8 decode window 0.41 / 0.29 vs 0.24 ms a layer), so it
    // stays off unless requested.
    static const int fuse_env = [] { const char* v = std::getenv("STRATA_EXL3_DEC_FUSE"); return v ? std::atoi(v) : 0; }();   // 0 off (default), 1 both, 2 down only - measured slower (P8), research
    const int Mrows = max_rows;
    const size_t lds_gu = (size_t) Mrows * H * sizeof(float), lds_d = (size_t) Mrows * FF * sizeof(float);
    const bool fuse = fuse_env != 0 && d.gate.cb == 2 && d.down.cb == 2 && lds_gu <= 61440 && lds_d <= 61440 && d.gate.bits <= 6 &&
                      d.down.bits <= 6 && d.gate.bits >= 2 && d.down.bits >= 2;
    const bool fuse_gu = fuse && fuse_env == 1;
    if (!fuse_gu) moe_prescale_gu_kernel<<<dim3(cap_entries, H / 128, 2), 128, 0, st>>>(m);
    GemvArgs g;
    g.blobs = (const uint8_t* const*) grp_ptr; g.gstart = grp_start; g.d_n = n_groups;
    g.toff[0] = d.gate.trellis_off; g.toff[1] = d.up.trellis_off;
    g.xh = m.xh_gu; g.xh_job = 2L * H; g.xh_role = H; g.xh_row = 2L * H;
    g.z = m.z_gu; g.z_job = 2L * FF; g.z_role = FF; g.z_row = 2L * FF;
    g.ki = d.gate.ki; g.nj = d.gate.nj; g.rows = max_rows;
    const int M = max_rows <= 1 ? 1 : max_rows <= 2 ? 2 : max_rows <= 4 ? 4 : 8;
    // STRATA_EXL3_GROUP_SPLIT=1 (opt-in, research): the one-row groups on the M = 1 kernel,
    // the others on the M-row one; each group's arithmetic is the same either way (measured: 40 entries / 38 groups
    // 0.241 -> 0.198 ms in tests/exl3_fused_parity "decode window", uniform random experts) - but the engine's C8 batch
    // window measured no gain (187.5 vs 190.9-193.6 rows/s): its groups overlap more than uniform; off by default
    static const bool split = [] { const char* v = std::getenv("STRATA_EXL3_GROUP_SPLIT"); return v && v[0] == '1'; }();
    auto gemv = [&](const GemvArgs& a, int roles, int bits, int cb) {
        auto one = [&](const GemvArgs& c, int m) {
            if (cb == 2) launch_gemv_cb<2>(bits, c, cap_entries, roles, m, st);
            else if (cb == 1) launch_gemv_cb<1>(bits, c, cap_entries, roles, m, st);
            else launch_gemv_cb<0>(bits, c, cap_entries, roles, m, st);
        };
        GemvArgs c = a; c.rows = M;
        if (split && M > 1) {
            GemvArgs c1 = a; c1.rows = 1; c1.only = 1;
            one(c1, 1);
            c.only = 2;
        }
        one(c, M);
    };
    if (fuse_gu) {
        GemvArgs c = g; c.rows = M;
        c.fx = x; c.fx_row = x_row; c.ftok = ent_tok; c.fsuh[0] = d.gate.suh_off; c.fsuh[1] = d.up.suh_off;
        launch_gemv_fused<1>(d.gate.bits, 2, c, cap_entries, 2, M, lds_gu, st);
    } else {
        static const bool gu_mid_env = [] { const char* v = std::getenv("STRATA_EXL3_GU_MID"); return v && v[0] == '1'; }();   // opt-in: measured slower (P8, 0.246 vs 0.226 ms)
        GuMidArgs gm{};
        gm.grp_ptr = grp_ptr; gm.gstart = grp_start; gm.n_groups = n_groups; gm.xh = m.xh_gu; gm.xh_d = m.xh_d;
        gm.toff[0] = d.gate.trellis_off; gm.toff[1] = d.up.trellis_off; gm.svh_off[0] = d.gate.svh_off;
        gm.svh_off[1] = d.up.svh_off; gm.suh_d_off = d.down.suh_off; gm.ki = d.gate.ki; gm.nj = d.gate.nj;
        if (!fuse && gu_mid_env && d.gate.cb == 2 && d.up.cb == 2 && launch_gu_mid(d.gate.bits, gm, cap_entries, M, FF, st)) {
        } else {
            gemv(g, 2, d.gate.bits, d.gate.cb);
            if (!fuse) moe_mid_kernel<<<dim3(cap_entries, FF / 128), 128, 0, st>>>(m);
        }
    }
    GemvArgs dn;
    dn.blobs = (const uint8_t* const*) grp_ptr; dn.gstart = grp_start; dn.d_n = n_groups;
    dn.toff[0] = d.down.trellis_off;
    dn.xh = m.xh_d; dn.xh_job = FF; dn.xh_row = FF;
    dn.z = m.z_d; dn.z_job = H; dn.z_row = H;
    dn.ki = d.down.ki; dn.nj = d.down.nj;
    static const bool down_post_env = [] { const char* v = std::getenv("STRATA_EXL3_DOWN_POST"); return v && v[0] == '1'; }();   // opt-in: -6% a layer in isolation, no end-to-end gain (P8)
    if (fuse) {
        GemvArgs c = dn; c.rows = M;
        c.fz = m.z_gu; c.fsvh_g = d.gate.svh_off; c.fsvh_u = d.up.svh_off; c.fsuh_d = d.down.suh_off;
        launch_gemv_fused<2>(d.down.bits, 2, c, cap_entries, 1, M, lds_d, st);
        moe_post_down_kernel<<<dim3(cap_entries, H / 128), 128, 0, st>>>(m);
    } else if (down_post_env && d.down.cb == 2 && H % 128 == 0 && d.down.nj == H / 16) {
        DownPostArgs dp{};
        dp.grp_ptr = grp_ptr; dp.gstart = grp_start; dp.n_groups = n_groups;
        dp.xh = m.xh_d; dp.dst = ent_dst; dp.out = out; dp.out_row = out_row;
        dp.toff = d.down.trellis_off; dp.svh_off = d.down.svh_off; dp.ki = d.down.ki; dp.nj = d.down.nj;
        if (!launch_down_post(d.down.bits, dp, cap_entries, M, H, st)) {
            gemv(dn, 1, d.down.bits, d.down.cb);
            moe_post_down_kernel<<<dim3(cap_entries, H / 128), 128, 0, st>>>(m);
        }
    } else {
        gemv(dn, 1, d.down.bits, d.down.cb);
        moe_post_down_kernel<<<dim3(cap_entries, H / 128), 128, 0, st>>>(m);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

namespace {
template <int CB>
__global__ void codebook_check_kernel(uint32_t* out) {
    const uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;   // two windows per thread: w and w ^ 0x8000
    if (w >= 32768u) return;
    float a, b;
    decode_pair<CB>(w, w | 0x8000u, a, b);
#if defined(STRATA_USE_HIP)
    const _Float16 ha = (_Float16) a, hb = (_Float16) b;
    uint16_t ua, ub;
    memcpy(&ua, &ha, 2); memcpy(&ub, &hb, 2);
    out[w] = ua; out[w | 0x8000u] = ub;
#else
    out[w] = __half_as_ushort(__float2half_rn(a)); out[w | 0x8000u] = __half_as_ushort(__float2half_rn(b));
#endif
}
}  // namespace

void exl3_fused_codebook(int cb, uint32_t* out_dev, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (cb == 2) codebook_check_kernel<2><<<128, 256, 0, st>>>(out_dev);
    else if (cb == 1) codebook_check_kernel<1><<<128, 256, 0, st>>>(out_dev);
    else codebook_check_kernel<0><<<128, 256, 0, st>>>(out_dev);
}

// ---- full reconstruction of W = diag(suh) . H128 . W_hat . H128 . diag(svh) as fp16, written TRANSPOSED
// [out][in] (the prefill GEMMs' weight form).  One workgroup per 128x128 block (in-block bi, out-block bj); the block
// lives in LDS as f32 (exactly 64 KiB, XOR-swizzled so row and column walks are both bank-conflict free).  Same
// arithmetic as the CPU exl3_reconstruct_weight up to f32 summation order: decode -> H over in -> H over out ->
// (w * suh) * svh -> fp16.
namespace {
__device__ __forceinline__ int lds_at(int i, int j) { return i * 128 + (j ^ (i & 31)); }

// 128-point natural-order Sylvester FWHT of the values a lane holds at index L + 32 q (q = 0..3), normalized
__device__ __forceinline__ void fwht128_lanes(float (&x)[4], int lane) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float o = EXL3_SHFL_XOR(x[q], h);
            x[q] = (lane & h) ? (o - x[q]) : (x[q] + o);
        }
    }
    // h = 32: q ^ 1, h = 64: q ^ 2 (inside the lane)
    float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
    x[0] = a0 + a2; x[2] = a0 - a2; x[1] = a1 + a3; x[3] = a1 - a3;
#pragma unroll
    for (int q = 0; q < 4; ++q) x[q] *= kHadScale;
}

template <int K, int CB>
__device__ __forceinline__ void recon_block(float* w, const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                                            int ki, int nj, int bi, int bj, int bj0, uint16_t* out, long out_stride) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int W16 = 16 * K, NW = 8 * K, RING = 256 * K;
    constexpr int NL = lane_words(K);
    const int r0 = (lane & 3) * 2, c0 = lane >> 2;
    const int s = (8 * lane + 1) * K - 16 + RING, iF = s >> 5;
    int off[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) off[j] = s + j * K - 32 * iF;
    int widx[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) widx[q] = (iF + (q < NL ? q : 0)) % NW;
    // phase 1: the block's 64 tiles, 8 per wave
    for (int t = wave; t < 64; t += 8) {
        const int ti = t >> 3, tj = t & 7;
        const uint32_t* p32 = (const uint32_t*) (trellis + ((size_t) (bi * 8 + ti) * nj + (bj * 8 + tj)) * W16);
        uint32_t wv[4] = {0, 0, 0, 0};
#pragma unroll
        for (int q = 0; q < NL; ++q) wv[q] = p32[widx[q]];
        const uint64_t hi = ((uint64_t) wv[0] << 32) | wv[1], lo = ((uint64_t) wv[2] << 32) | wv[3];
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j += 2) decode_pair<CB>(window_at(hi, lo, off[j]), window_at(hi, lo, off[j + 1]), v[j], v[j + 1]);
        const int rb = ti * 16 + r0, cb = tj * 16 + c0;
        w[lds_at(rb, cb)] = v[0]; w[lds_at(rb + 1, cb)] = v[1]; w[lds_at(rb + 8, cb)] = v[2]; w[lds_at(rb + 9, cb)] = v[3];
        w[lds_at(rb, cb + 8)] = v[4]; w[lds_at(rb + 1, cb + 8)] = v[5]; w[lds_at(rb + 8, cb + 8)] = v[6]; w[lds_at(rb + 9, cb + 8)] = v[7];
    }
    __syncthreads();
    // phase 2: H over in (rows i) for every column j
    for (int j = wave; j < 128; j += 8) {
        float x[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) x[q] = w[lds_at(lane + 32 * q, j)];
        fwht128_lanes(x, lane);
#pragma unroll
        for (int q = 0; q < 4; ++q) w[lds_at(lane + 32 * q, j)] = x[q];
    }
    __syncthreads();
    // phase 3: H over out (columns j) for every row i, then the scales
    for (int i = wave; i < 128; i += 8) {
        float x[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) x[q] = w[lds_at(i, lane + 32 * q)];
        fwht128_lanes(x, lane);
        const float su = h16(suh[bi * 128 + i]);
#pragma unroll
        for (int q = 0; q < 4; ++q) w[lds_at(i, lane + 32 * q)] = (x[q] * su) * h16(svh[bj * 128 + lane + 32 * q]);
    }
    __syncthreads();
    // phase 4: transposed fp16 store, out row j (output channel), contiguous in i
    for (int j = wave; j < 128; j += 8) {
        uint16_t* o = out + (size_t) ((bj - bj0) * 128 + j) * out_stride + (size_t) bi * 128;
#pragma unroll
#if defined(STRATA_USE_HIP)
        for (int q = 0; q < 4; ++q) {
            const _Float16 hv = (_Float16) w[lds_at(lane + 32 * q, j)];
            uint16_t b; memcpy(&b, &hv, 2);
            o[lane + 32 * q] = b;
        }
#else
        for (int q = 0; q < 4; ++q) o[lane + 32 * q] = __half_as_ushort(__float2half_rn(w[lds_at(lane + 32 * q, j)]));
#endif
    }
}

template <int K, int CB>
__global__ void __launch_bounds__(256) recon_kernel(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                                                    int ki, int nj, int bj0, uint16_t* out, long out_stride) {
#if defined(STRATA_USE_HIP)
    __shared__ float w[128 * 128];
#else
    extern __shared__ float w[];   // sm_86: 64 KiB is above the 48 KiB static limit (dynamic LDS, see launch_recon_cb)
#endif
    recon_block<K, CB>(w, trellis, suh, svh, ki, nj, (int) blockIdx.x, (int) blockIdx.y + bj0, bj0, out, out_stride);
}

// one routed expert's three matrices in ONE launch: blockIdx.z = role (gate, up, down), blockIdx.x = the role's
// 128x128 block (bi fastest).  Each role's grid is in()/128 x out()/128 blocks (100 each for 2560 x 640).
struct ReconRole { const uint16_t* tr; const uint16_t* su; const uint16_t* sv; int ki, nj; uint16_t* out; long stride; };
struct ReconExpert { ReconRole r[3]; };
template <int K, int CB>
__global__ void __launch_bounds__(256) recon_expert_kernel(ReconExpert a) {
#if defined(STRATA_USE_HIP)
    __shared__ float w[128 * 128];
#else
    extern __shared__ float w[];   // sm_86: dynamic LDS (see launch_recon_cb)
#endif
    const ReconRole& r = a.r[blockIdx.z];
    const int nbi = r.ki / 8, nblk = nbi * (r.nj / 8);
    if ((int) blockIdx.x >= nblk) return;
    recon_block<K, CB>(w, r.tr, r.su, r.sv, r.ki, r.nj, (int) blockIdx.x % nbi, (int) blockIdx.x / nbi, 0, r.out, r.stride);
}

// reconstruct's block tile is 64 KiB of LDS.  gfx12 takes it as a static array; sm_86's static limit is 48 KiB, so the
// CUDA arm declares it as dynamic shared memory and opts in per kernel before the first launch (8.6: up to 99 KiB).
// EXL3_RECON_LDS_SIZE is the same 0 the original launches passed on gfx12, so the HIP expansion is unchanged text.
#if defined(STRATA_USE_HIP)
#define EXL3_RECON_LDS_SIZE 0
#else
#define EXL3_RECON_LDS_SIZE (128 * 128 * (int) sizeof(float))
#define EXL3_RECON_LDS_OPT_IN(...) cudaFuncSetAttribute(__VA_ARGS__, cudaFuncAttributeMaxDynamicSharedMemorySize, EXL3_RECON_LDS_SIZE)
#endif

template <int CB>
void launch_recon_cb(int bits, const uint16_t* tr, const uint16_t* su, const uint16_t* sv, int ki, int nj, int bj0, int nbj,
                     uint16_t* out, long stride, cudaStream_t st) {
    const dim3 grid((unsigned) (ki / 8), (unsigned) nbj);
#if !defined(STRATA_USE_HIP)
    EXL3_RECON_LDS_OPT_IN(recon_kernel<2, CB>);
    EXL3_RECON_LDS_OPT_IN(recon_kernel<3, CB>);
    EXL3_RECON_LDS_OPT_IN(recon_kernel<4, CB>);
    EXL3_RECON_LDS_OPT_IN(recon_kernel<5, CB>);
    EXL3_RECON_LDS_OPT_IN(recon_kernel<6, CB>);
    EXL3_RECON_LDS_OPT_IN(recon_kernel<7, CB>);
    EXL3_RECON_LDS_OPT_IN(recon_kernel<8, CB>);
#endif
    switch (bits) {
    case 2: recon_kernel<2, CB><<<grid, 256, EXL3_RECON_LDS_SIZE, st>>>(tr, su, sv, ki, nj, bj0, out, stride); break;
    case 3: recon_kernel<3, CB><<<grid, 256, EXL3_RECON_LDS_SIZE, st>>>(tr, su, sv, ki, nj, bj0, out, stride); break;
    case 4: recon_kernel<4, CB><<<grid, 256, EXL3_RECON_LDS_SIZE, st>>>(tr, su, sv, ki, nj, bj0, out, stride); break;
    case 5: recon_kernel<5, CB><<<grid, 256, EXL3_RECON_LDS_SIZE, st>>>(tr, su, sv, ki, nj, bj0, out, stride); break;
    case 6: recon_kernel<6, CB><<<grid, 256, EXL3_RECON_LDS_SIZE, st>>>(tr, su, sv, ki, nj, bj0, out, stride); break;
    case 7: recon_kernel<7, CB><<<grid, 256, EXL3_RECON_LDS_SIZE, st>>>(tr, su, sv, ki, nj, bj0, out, stride); break;
    case 8: recon_kernel<8, CB><<<grid, 256, EXL3_RECON_LDS_SIZE, st>>>(tr, su, sv, ki, nj, bj0, out, stride); break;
    default: throw std::runtime_error("exl3 reconstruct: unsupported bitrate " + std::to_string(bits));
    }
}
}  // namespace

bool exl3_reconstruct_f16(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh, int ki, int nj, int bits,
                          int cb, int frac, int out0, int out_rows, uint16_t* out, long out_stride, void* stream) {
    if (frac != 0 || ki % 8 || nj % 8 || out0 % 128 || out_rows % 128 || out_rows <= 0 || out0 + out_rows > nj * 16 ||
        ((uintptr_t) trellis & 3))
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    const int bj0 = out0 / 128, nbj = out_rows / 128;
    if (cb == 2) launch_recon_cb<2>(bits, trellis, suh, svh, ki, nj, bj0, nbj, out, out_stride, st);
    else if (cb == 1) launch_recon_cb<1>(bits, trellis, suh, svh, ki, nj, bj0, nbj, out, out_stride, st);
    else launch_recon_cb<0>(bits, trellis, suh, svh, ki, nj, bj0, nbj, out, out_stride, st);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool exl3_reconstruct_expert_f16(const uint8_t* blob, const core::Exl3ExpertDesc& d, uint16_t* gu, uint16_t* down,
                                 void* stream) {
    // one launch for the three roles when they share the rate and codebook (the Flash-Next experts: K4 mul1)
    if (d.gate.bits == d.up.bits && d.up.bits == d.down.bits && d.gate.cb == d.up.cb && d.up.cb == d.down.cb &&
        !d.gate.frac && !d.up.frac && !d.down.frac && d.gate.cb == 2 && d.gate.bits == 4 &&
        ((d.gate.trellis_off | d.up.trellis_off | d.down.trellis_off | (uintptr_t) blob) & 3) == 0) {
        const int H = d.gate.in();
        ReconExpert a;
        const core::Exl3RoleDesc* rr[3] = {&d.gate, &d.up, &d.down};
        uint16_t* outs[3] = {gu, gu + H, down};
        const long strides[3] = {2L * H, 2L * H, (long) d.down.in()};
        int nmax = 0;
        for (int i = 0; i < 3; ++i) {
            a.r[i] = {(const uint16_t*) (blob + rr[i]->trellis_off), (const uint16_t*) (blob + rr[i]->suh_off),
                      (const uint16_t*) (blob + rr[i]->svh_off), rr[i]->ki, rr[i]->nj, outs[i], strides[i]};
            nmax = std::max(nmax, (rr[i]->ki / 8) * (rr[i]->nj / 8));
        }
#if !defined(STRATA_USE_HIP)
        EXL3_RECON_LDS_OPT_IN(recon_expert_kernel<4, 2>);
#endif
        recon_expert_kernel<4, 2><<<dim3(nmax, 1, 3), 256, EXL3_RECON_LDS_SIZE, (cudaStream_t) stream>>>(a);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    const core::Exl3RoleDesc* r[3] = {&d.gate, &d.up, &d.down};
    auto tr = [&](int i) { return (const uint16_t*) (blob + r[i]->trellis_off); };
    auto su = [&](int i) { return (const uint16_t*) (blob + r[i]->suh_off); };
    auto sv = [&](int i) { return (const uint16_t*) (blob + r[i]->svh_off); };
    const int H = d.gate.in(), FF = d.gate.out();
    // gate/up interleaved [2*FF][H]: gate row f at 2f, up row f at 2f + 1 (swiglu_interleaved's layout)
    return exl3_reconstruct_f16(tr(0), su(0), sv(0), d.gate.ki, d.gate.nj, d.gate.bits, d.gate.cb, d.gate.frac, 0, FF,
                                gu, 2L * H, stream) &&
           exl3_reconstruct_f16(tr(1), su(1), sv(1), d.up.ki, d.up.nj, d.up.bits, d.up.cb, d.up.frac, 0, FF,
                                gu + H, 2L * H, stream) &&
           exl3_reconstruct_f16(tr(2), su(2), sv(2), d.down.ki, d.down.nj, d.down.bits, d.down.cb, d.down.frac, 0, H,
                                down, (long) FF, stream);
}

// ---------------------------------------------------------------------------------------------------
// The prompt path's routed experts without a rebuilt W: the trellis is decoded straight into the WMMA B
// fragment (gfx12), the rotations stay on the activation side (Radiance exl3r4d_prefill's arrangement):
//   xr = f16(H128(f16(x) * suh))                     (prep, per row and role, in fragment order)
//   z  = xr . W_hat                                   (f16 WMMA, f32 accumulators)
//   gate/up epilogue: g = H128(z_g) * svh_g, u = H128(z_u) * svh_u, h = f16(silu(g) * u),
//                     hr = f16(H128(h * suh_d))      (down's A rows: its 128-input block is this block)
//   down epilogue:    y = H128(z_d) * svh_d          (f32 rows for moe_scatter_add)
// K ordering: lane (n = l & 15, h = l >> 4) of a 16x16 tile takes the rows KS(h) = 4h + {0,1,8,9,2,3,10,11};
// those are tile positions 8 L' + j with L' = 4 (n % 8) + 2h + {0,1}, j = 4 (n / 8) + {0..3} (tensor_core_perm), i.e.
// for each of the two L' four windows of one word pair (K = 4).  A rows are stored in the same order.
// A workgroup: MT rows of one expert x 128 output columns, 8 waves (one 16-column tile each, MT/16 WMMAs per decoded
// tile); the epilogues pass through 32 KB of LDS 64 rows at a time (silu(gate) waits in registers).
#if defined(STRATA_USE_HIP)
namespace {
typedef _Float16 pf_h8 __attribute__((ext_vector_type(8)));
typedef float pf_f8 __attribute__((ext_vector_type(8)));
constexpr int kPfGroup = 64;
constexpr int kPfHalf = 64;   // rows an epilogue pass

struct PfGroupArgs {
    const uint8_t* blob[kPfGroup];
    int o[kPfGroup], nr[kPfGroup];
    int rb0[kPfGroup + 1];   // row-block prefix (MT rows a block)
    int n;
    const int32_t* row_tok;  // null: xs holds the group's rows; else row r reads xs row row_tok[r] (no gathered copy)
    uint32_t g_tr, g_su, g_sv, u_tr, u_su, u_sv, d_tr, d_su, d_sv;
    int H, FF;
};

__device__ __forceinline__ int pf_entry(const PfGroupArgs& a, int rb) {
    int lo = 0, hi = a.n - 1;   // the last e with rb0[e] <= rb
#pragma unroll 1
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (a.rb0[mid] <= rb) lo = mid; else hi = mid - 1;
    }
    return lo;
}
// position of in-tile row kk inside the lane-half-major fragment order
__device__ __forceinline__ int pf_fpos(int kk) {
    const int h = (kk >> 2) & 1, b = kk - 4 * h;
    return h * 8 + ((b & 1) | ((b >> 3) << 1) | (((b >> 1) & 1) << 2));
}
__device__ __forceinline__ half2_t pf_dec2(uint32_t wa, uint32_t wb) {
    const uint32_t sa = __builtin_amdgcn_sad_u8(wa * 0x83DCD12Du, 0u, 0x6400u);
    const uint32_t sb = __builtin_amdgcn_sad_u8(wb * 0x83DCD12Du, 0u, 0x6400u);
    const uint32_t packed = sa | (sb << 16);
    half2_t hv;
    memcpy(&hv, &packed, 4);
    return __builtin_elementwise_fma(hv, half2_t{(_Float16) 0.0067672729492187500f, (_Float16) 0.0067672729492187500f},
                                     half2_t{(_Float16) -10.3828125f, (_Float16) -10.3828125f});
}
// the lane's B fragment of one K4 mul1 tile (32 words)
__device__ __forceinline__ pf_h8 pf_bfrag(const uint32_t* tw, int jm, int j0, int j1, int sh0) {
    const uint64_t p0 = ((uint64_t) tw[jm] << 32) | tw[j0];
    const uint64_t p1 = ((uint64_t) tw[j0] << 32) | tw[j1];
    const half2_t a0 = pf_dec2((uint32_t) (p0 >> sh0) & 0xFFFFu, (uint32_t) (p0 >> (sh0 - 4)) & 0xFFFFu);
    const half2_t a1 = pf_dec2((uint32_t) (p0 >> (sh0 - 8)) & 0xFFFFu, (uint32_t) (p0 >> (sh0 - 12)) & 0xFFFFu);
    const half2_t b0 = pf_dec2((uint32_t) (p1 >> sh0) & 0xFFFFu, (uint32_t) (p1 >> (sh0 - 4)) & 0xFFFFu);
    const half2_t b1 = pf_dec2((uint32_t) (p1 >> (sh0 - 8)) & 0xFFFFu, (uint32_t) (p1 >> (sh0 - 12)) & 0xFFFFu);
    return pf_h8{a0.x, a0.y, a1.x, a1.y, b0.x, b0.y, b1.x, b1.y};
}
__device__ __forceinline__ pf_f8 pf_mma(pf_h8 a, pf_h8 b, pf_f8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();   // the host gate (pf_device_ok) launches these on gfx12 only
    return c;
#endif
}
__device__ __forceinline__ uint16_t pf_f16bits(float v) { const _Float16 h = (_Float16) v; uint16_t b; memcpy(&b, &h, 2); return b; }

template <int MT>
__device__ __forceinline__ void pf_block_rows(const PfGroupArgs& a, int rb, int& e, int& r0, int& nrow) {
    e = pf_entry(a, rb);
    r0 = a.o[e] + (rb - a.rb0[e]) * MT;
    nrow = min(MT, a.o[e] + a.nr[e] - r0);
}

// xr[row][role][H]: grid (row block, role * NC + chunk); 8 waves over the block's rows
template <int MT>
__global__ void __launch_bounds__(256) pf_prep_kernel(PfGroupArgs a, const uint16_t* xs, uint16_t* xr) {
    int e, r0, nrow;
    pf_block_rows<MT>(a, blockIdx.x, e, r0, nrow);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int H = a.H, NC = H / 128, role = blockIdx.y / NC, c = blockIdx.y % NC;
    const uint16_t* su = (const uint16_t*) (a.blob[e] + (role ? a.u_su : a.g_su)) + c * 128;
    float sv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) sv[q] = h16(su[lane + 32 * q]);
    const int fp = pf_fpos(lane & 15);
    for (int row = wave; row < nrow; row += 8) {
        const size_t xr_row = a.row_tok != nullptr ? (size_t) a.row_tok[r0 + row] : (size_t) (r0 + row);
        const uint16_t* x = xs + xr_row * H + c * 128;
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = h16(x[lane + 32 * q]) * sv[q];
        fwht128_lanes(v, lane);
        uint16_t* dst = xr + (size_t) (r0 + row) * 2 * H + (size_t) role * H;
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[(c * 8 + (lane + 32 * q) / 16) * 16 + fp] = pf_f16bits(v[q]);
    }
}

// any integer K (mul1): the lane's 8 windows are two runs of 4 consecutive positions; each run spans at most three
// words of the tile's ring (16 + 3K <= 34 bits from any offset), the same three for every tile, so the word indices and
// the windows' bit offsets are worked out once per lane (pf_gen_plan) and each tile costs six word loads
template <int K>
struct PfGenPlan { int w[2][3]; int off[8]; };
template <int K>
__device__ __forceinline__ PfGenPlan<K> pf_gen_plan(int lane) {
    constexpr int RING = 256 * K, NW = 8 * K;
    const int n = lane & 15, h = lane >> 4;
    PfGenPlan<K> pl;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const int p0 = 8 * (4 * (n & 7) + 2 * h + g) + 4 * (n >> 3);
        const int b0 = ((p0 + 1) * K - 16 + RING) % RING, w0 = b0 >> 5;
#pragma unroll
        for (int i = 0; i < 3; ++i) pl.w[g][i] = (w0 + i) % NW;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int rel = ((p0 + s + 1) * K - 16 + RING) % RING - w0 * 32;
            if (rel < 0) rel += RING;
            pl.off[g * 4 + s] = rel;
        }
    }
    return pl;
}
template <int K>
__device__ __forceinline__ pf_h8 pf_bfrag_gen(const uint32_t* tw, const PfGenPlan<K>& pl) {
    uint32_t win[8];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint64_t hi = ((uint64_t) tw[pl.w[g][0]] << 32) | tw[pl.w[g][1]];
        const uint64_t lo = (uint64_t) tw[pl.w[g][2]] << 32;
#pragma unroll
        for (int s = 0; s < 4; ++s) win[g * 4 + s] = window_at(hi, lo, pl.off[g * 4 + s]) & 0xFFFFu;
    }
    const half2_t a0 = pf_dec2(win[0], win[1]), a1 = pf_dec2(win[2], win[3]);
    const half2_t b0 = pf_dec2(win[4], win[5]), b1 = pf_dec2(win[6], win[7]);
    return pf_h8{a0.x, a0.y, a1.x, a1.y, b0.x, b0.y, b1.x, b1.y};
}

// one role's K loop for an MT-row block: the wave owns tile column tn; acc[mb] covers rows mb*16 .. +16
template <int MT, int K>
__device__ __forceinline__ void pf_kloop(const uint32_t* tr, int ki, int nj, int tn, const uint16_t* arow_base, size_t arow_stride,
                                         int r0, int nrow, int lane, pf_f8 (&acc)[MT / 16]) {
    const int n = lane & 15, h = lane >> 4;
    const int j0 = 4 * (n & 7) + 2 * h, jm = (j0 + 31) & 31, j1 = j0 + 1;
    const int sh0 = 28 - 4 * (4 * (n >> 3));
    PfGenPlan<K> pl{};
    if constexpr (K != 4) pl = pf_gen_plan<K>(lane);
    const int nmb = (nrow + 15) >> 4;   // live row blocks (uniform)
#pragma unroll
    for (int mb = 0; mb < MT / 16; ++mb) acc[mb] = pf_f8{0, 0, 0, 0, 0, 0, 0, 0};
    const uint16_t* ap[MT / 16];
    bool live[MT / 16];
#pragma unroll
    for (int mb = 0; mb < MT / 16; ++mb) {
        const int row = mb * 16 + n;
        live[mb] = row < nrow;
        ap[mb] = arow_base + (size_t) (r0 + (live[mb] ? row : 0)) * arow_stride + h * 8;
    }
    constexpr int TW = 8 * K;   // words a tile
    const uint32_t* tp = tr + (size_t) tn * TW;
    const size_t tstep = (size_t) nj * TW;
#ifndef EXL3_PF_KU
#define EXL3_PF_KU 2
#endif
#pragma unroll EXL3_PF_KU
    for (int tk = 0; tk < ki; ++tk, tp += tstep) {
        pf_h8 b;
        if constexpr (K == 4) b = pf_bfrag(tp, jm, j0, j1, sh0);
        else b = pf_bfrag_gen<K>(tp, pl);
#pragma unroll
        for (int mb = 0; mb < MT / 16; ++mb) {
            if (mb >= nmb) break;
            pf_h8 av = pf_h8{0, 0, 0, 0, 0, 0, 0, 0};
            if (live[mb]) { const uint4 q = *(const uint4*) (ap[mb] + tk * 16); av = __builtin_bit_cast(pf_h8, q); }
            acc[mb] = pf_mma(av, b, acc[mb]);
        }
    }
}

// the same K loop with the A rows staged in LDS a chunk of 128 k at a time (MT = 64): the 8 waves of the workgroup
// read their fragments from one copy instead of each loading every row from L2 (8x the A traffic).  Double-buffered:
// the next chunk's global loads are in flight while this chunk's WMMAs run.  Row pitch 136 halves (272 B) keeps a
// fragment read free of bank conflicts.  Every thread of the workgroup must call it (it syncs); on return the LDS
// is free for the epilogue.
constexpr int kPfApitch = 136;
constexpr int kPfLdsBytes = 2 * 64 * kPfApitch * 2;   // 34816
// MT = 128 (STRATA_EXL3_PF_MT=128): one decoded B tile feeds 8 row tiles instead of 4 (the decode is the limit on
// gfx1201 at 64 rows: 120 rows of an expert cost two 64-row blocks, each decoding every tile).  Two 128-row chunks do
// not fit the LDS, so one buffer: the next chunk waits in registers while this one is multiplied, two syncs a chunk.
template <int K, int MT = 64>
__device__ __forceinline__ void pf_kloop_lds(const uint32_t* tr, int ki, int nj, int tn, const uint16_t* arow_base, size_t arow_stride,
                                             int r0, int nrow, int lane, pf_f8 (&acc)[MT / 16], uint16_t* lds) {
    static_assert(MT == 64 || MT == 128, "pf_kloop_lds: 64 or 128 rows");
    constexpr int NB = MT == 64 ? 2 : 1;   // LDS buffers
    const int n = lane & 15, h = lane >> 4;
    const int j0 = 4 * (n & 7) + 2 * h, jm = (j0 + 31) & 31, j1 = j0 + 1;
    const int sh0 = 28 - 4 * (4 * (n >> 3));
    PfGenPlan<K> pl{};
    if constexpr (K != 4) pl = pf_gen_plan<K>(lane);
    const int nmb = (nrow + 15) >> 4;
#pragma unroll
    for (int mb = 0; mb < MT / 16; ++mb) acc[mb] = pf_f8{0, 0, 0, 0, 0, 0, 0, 0};
    // the thread's share of a chunk: rows t/4 (+ 64 for MT = 128), halves [(t%4)*32, +32)
    constexpr int RP = MT / 64;   // row passes
    const int t = threadIdx.x, lrow = t >> 2, seg = t & 3;
    uint4 pre[RP][4];
    auto gload = [&](int c) {
#pragma unroll
        for (int rp = 0; rp < RP; ++rp) {
            const int rr = lrow + 64 * rp;
            if (rr >= (nmb << 4)) continue;   // #627 live-row bound, fully-dead fragments only: rows >= nmb*16 (fragment rr>>4 >= nmb) reach no MMA (the K loop breaks at mb >= nmb) and no epilogue
            const bool live = rr < nrow;
            const uint16_t* g = arow_base + (size_t) (r0 + (live ? rr : 0)) * arow_stride + seg * 32 + c * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) pre[rp][i] = live ? *(const uint4*) (g + i * 8) : uint4{0, 0, 0, 0};
        }
    };
    auto sstore = [&](int buf) {
#pragma unroll
        for (int rp = 0; rp < RP; ++rp) {
            if (lrow + 64 * rp >= (nmb << 4)) continue;   // same bound as gload: no MMA fragment reads LDS rows >= nmb*16; every read row is written every chunk
            uint16_t* d = lds + (size_t) buf * MT * kPfApitch + (lrow + 64 * rp) * kPfApitch + seg * 32;
#pragma unroll
            for (int i = 0; i < 4; ++i) *(uint4*) (d + i * 8) = pre[rp][i];
        }
    };
    const int nc = ki / 8;
    gload(0);
    sstore(0);
    __syncthreads();
    constexpr int TW = 8 * K;
    const size_t tstep = (size_t) nj * TW;
    const uint32_t* tp = tr + (size_t) tn * TW;
#pragma unroll 1
    for (int c = 0; c < nc; ++c) {
        if (c + 1 < nc) gload(c + 1);
        const uint16_t* ab = lds + (size_t) (NB == 2 ? (c & 1) : 0) * MT * kPfApitch + n * kPfApitch + h * 8;
#pragma unroll 2
        for (int kk = 0; kk < 8; ++kk, tp += tstep) {
            pf_h8 b;
            if constexpr (K == 4) b = pf_bfrag(tp, jm, j0, j1, sh0);
            else b = pf_bfrag_gen<K>(tp, pl);
#pragma unroll
            for (int mb = 0; mb < MT / 16; ++mb) {
                if (mb >= nmb) break;
                const uint4 q = *(const uint4*) (ab + mb * 16 * kPfApitch + kk * 16);
                acc[mb] = pf_mma(__builtin_bit_cast(pf_h8, q), b, acc[mb]);
            }
        }
        if constexpr (NB == 2) {
            if (c + 1 < nc) sstore((c + 1) & 1);
            __syncthreads();
        } else {
            __syncthreads();   // every wave has read this chunk
            if (c + 1 < nc) sstore(0);
            __syncthreads();
        }
    }
}

// rows [p*64, p*64 + 64) of the accumulators into zs (caller syncs around it)
template <int MT>
__device__ __forceinline__ void pf_stage(float (*zs)[128], const pf_f8 (&acc)[MT / 16], int p, int nmb, int wave, int lane) {
    const int n = lane & 15, h = lane >> 4;
#pragma unroll
    for (int mb = 0; mb < MT / 16; ++mb) {
        if (mb / 4 != p || mb >= nmb) continue;   // row blocks >= nmb hold no live row: their zs rows are read by no epilogue
#pragma unroll
        for (int i = 0; i < 8; ++i) zs[(mb % 4) * 16 + 8 * h + i][wave * 16 + n] = acc[mb][i];
    }
}

template <int MT>
__global__ void __launch_bounds__(256) pf_gu_kernel(PfGroupArgs a, const uint16_t* xr, uint16_t* hr) {
    __shared__ __attribute__((aligned(16))) uint8_t smem[MT < 64 ? MT * 128 * sizeof(float) : kPfLdsBytes];   // A chunks in the K loops, then zs (32 KB);
    float (*zs)[128] = reinterpret_cast<float (*)[128]>(smem);              // silu(gate) waits in registers
    int e, r0, nrow;
    pf_block_rows<MT>(a, blockIdx.y, e, r0, nrow);
    const int cb = blockIdx.x;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int H = a.H, FF = a.FF, ki = H / 16, nj = FF / 16, tn = cb * 8 + wave;
    const uint8_t* blob = a.blob[e];
    constexpr int NP = (MT + kPfHalf - 1) / kPfHalf, RW = (MT < kPfHalf ? MT : kPfHalf) / 8;   // passes; rows a wave a pass
    pf_f8 acc[MT / 16];
    float sgr[NP][RW][4];
    const int nmb = (nrow + 15) >> 4;   // live row blocks: bound the zs stage below
    // gate
    if constexpr (MT == 64 || MT == 128) pf_kloop_lds<4, MT>((const uint32_t*) (blob + a.g_tr), ki, nj, tn, xr, (size_t) 2 * H, r0, nrow, lane, acc, (uint16_t*) smem);
    else pf_kloop<MT, 4>((const uint32_t*) (blob + a.g_tr), ki, nj, tn, xr, (size_t) 2 * H, r0, nrow, lane, acc);
    const uint16_t* svg = (const uint16_t*) (blob + a.g_sv) + cb * 128;
    float sgv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) sgv[q] = h16(svg[lane + 32 * q]);
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        if (p * kPfHalf >= nrow) break;
        if (p > 0) __syncthreads();
        pf_stage<MT>(zs, acc, p, nmb, wave, lane);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            const int row = wave + 8 * k;
            if (p * kPfHalf + row >= nrow) break;
            float g[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) g[q] = zs[row][lane + 32 * q];
            fwht128_lanes(g, lane);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float gv = g[q] * sgv[q];
                sgr[p][k][q] = gv / (1.0f + __expf(-gv));
            }
        }
    }
    // up
    __syncthreads();   // the gate epilogue's zs reads are done before the K loop refills the LDS
    if constexpr (MT == 64 || MT == 128) pf_kloop_lds<4, MT>((const uint32_t*) (blob + a.u_tr), ki, nj, tn, xr + H, (size_t) 2 * H, r0, nrow, lane, acc, (uint16_t*) smem);
    else pf_kloop<MT, 4>((const uint32_t*) (blob + a.u_tr), ki, nj, tn, xr + H, (size_t) 2 * H, r0, nrow, lane, acc);
    const uint16_t* svu = (const uint16_t*) (blob + a.u_sv) + cb * 128;
    const uint16_t* sud = (const uint16_t*) (blob + a.d_su) + cb * 128;
    float suv[4], sdv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) { suv[q] = h16(svu[lane + 32 * q]); sdv[q] = h16(sud[lane + 32 * q]); }
    const int fp = pf_fpos(lane & 15);
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        if (p * kPfHalf >= nrow) break;
        __syncthreads();   // zs free
        pf_stage<MT>(zs, acc, p, nmb, wave, lane);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < RW; ++k) {
            const int row = wave + 8 * k;
            if (p * kPfHalf + row >= nrow) break;
            float u[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) u[q] = zs[row][lane + 32 * q];
            fwht128_lanes(u, lane);
            float d[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float hv = half_round(sgr[p][k][q] * (u[q] * suv[q]));
                d[q] = hv * sdv[q];
            }
            fwht128_lanes(d, lane);
            uint16_t* dst = hr + (size_t) (r0 + p * kPfHalf + row) * FF;
#pragma unroll
            for (int q = 0; q < 4; ++q) dst[(cb * 8 + (lane + 32 * q) / 16) * 16 + fp] = pf_f16bits(d[q]);
        }
    }
}

template <int MT>
__global__ void __launch_bounds__(256) pf_down_kernel(PfGroupArgs a, const uint16_t* hr, float* y) {
    __shared__ __attribute__((aligned(16))) uint8_t smem[MT < 64 ? MT * 128 * sizeof(float) : kPfLdsBytes];
    float (*zs)[128] = reinterpret_cast<float (*)[128]>(smem);
    int e, r0, nrow;
    pf_block_rows<MT>(a, blockIdx.y, e, r0, nrow);
    const int cb = blockIdx.x;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int H = a.H, FF = a.FF, ki = FF / 16, nj = H / 16, tn = cb * 8 + wave;
    const uint8_t* blob = a.blob[e];
    pf_f8 acc[MT / 16];
    if constexpr (MT == 64 || MT == 128) pf_kloop_lds<4, MT>((const uint32_t*) (blob + a.d_tr), ki, nj, tn, hr, (size_t) FF, r0, nrow, lane, acc, (uint16_t*) smem);
    else pf_kloop<MT, 4>((const uint32_t*) (blob + a.d_tr), ki, nj, tn, hr, (size_t) FF, r0, nrow, lane, acc);
    const int nmb = (nrow + 15) >> 4;   // live row blocks (pf_stage writes no zs rows past them)
    const uint16_t* svd = (const uint16_t*) (blob + a.d_sv) + cb * 128;
    float sdv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) sdv[q] = h16(svd[lane + 32 * q]);
    const int npass = (nrow + kPfHalf - 1) / kPfHalf;
    for (int p = 0; p < npass; ++p) {
        if (p > 0) __syncthreads();
        pf_stage<MT>(zs, acc, p, nmb, wave, lane);
        __syncthreads();
        const int pr = min(kPfHalf, nrow - p * kPfHalf);
        for (int row = wave; row < pr; row += 8) {
            float v[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) v[q] = zs[row][lane + 32 * q];
            fwht128_lanes(v, lane);
            float* dst = y + (size_t) (r0 + p * kPfHalf + row) * H + cb * 128;
#pragma unroll
            for (int q = 0; q < 4; ++q) dst[lane + 32 * q] = v[q] * sdv[q];
        }
    }
}


// ---------------------------------------------------------------------------------------------------
// Small-M decode GEMV on WMMA (verify windows / batch slots, 2..16 rows): z[t][j] = sum_i xh[t][i] W_hat[i][j], the
// GEMV's grid (one 16-column tile a block, the 8 waves split K), but each decoded tile feeds ONE WMMA for all rows
// instead of rows x 8 FMAs a lane.  xh stays f32 in effect: it is split into hi = f16(xh) and lo = f16(xh - hi) and
// both products accumulate in f32 (a product of two fp16 values is exact in f32), so the result differs from the f32
// GEMV only in the summation order (~22 bits of xh kept).  The waves' partial tiles are summed in LDS.
template <int K>
__global__ void __launch_bounds__(256) smallm_gemv_kernel(const uint32_t* tr, const float* xh, long xh_row, int rows, float* z,
                                                          long z_row, int ki, int nj) {
    const int tn = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, h = lane >> 4;
    const int j0 = 4 * (n & 7) + 2 * h, jm = (j0 + 31) & 31, j1 = j0 + 1;
    const int sh0 = 28 - 4 * (4 * (n >> 3));
    PfGenPlan<K> pl{};
    if constexpr (K != 4) pl = pf_gen_plan<K>(lane);
    constexpr int TW = 8 * K;
    const bool live = n < rows;   // this lane's A row (m = n)
    const float* xr = xh + (size_t) (live ? n : 0) * xh_row + 4 * h;
    pf_f8 acc = pf_f8{0, 0, 0, 0, 0, 0, 0, 0};
    for (int tk = wave; tk < ki; tk += 8) {
        const uint32_t* tp = tr + ((size_t) tk * nj + tn) * TW;
        pf_h8 b;
        if constexpr (K == 4) b = pf_bfrag(tp, jm, j0, j1, sh0);
        else b = pf_bfrag_gen<K>(tp, pl);
        pf_h8 ahi = pf_h8{0, 0, 0, 0, 0, 0, 0, 0}, alo = ahi;
        if (live) {
            const float4 p = *(const float4*) (xr + tk * 16), q = *(const float4*) (xr + tk * 16 + 8);
            const float v[8] = {p.x, p.y, q.x, q.y, p.z, p.w, q.z, q.w};   // KS(h) order: 4h+{0,1,8,9,2,3,10,11}
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const _Float16 hi = (_Float16) v[e];
                ahi[e] = hi;
                alo[e] = (_Float16) (v[e] - (float) hi);
            }
        }
        acc = pf_mma(ahi, b, acc);
        acc = pf_mma(alo, b, acc);
    }
    __shared__ float red[8][16][16];
#pragma unroll
    for (int i = 0; i < 8; ++i) red[wave][8 * h + i][n] = acc[i];
    __syncthreads();
    const int t = threadIdx.x >> 4, c = threadIdx.x & 15;   // 16 rows x 16 columns, one thread each
    if (t < rows) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[w][t][c];
        z[(size_t) t * z_row + tn * 16 + c] = s;
    }
}

bool pf_device_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static int ok[16] = {0};   // 0 unknown, 1 yes, -1 no
    if (dev < 0 || dev >= 16) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx120", 6) == 0) ? 1 : -1;
    }
    return ok[dev] > 0;
}
int pf_mt() {
    // unset: -1 (per group: 128 rows a block when its experts average more than 72 rows, else 64 - P8, gfx1201: 120 rows
    // 1.716 -> 1.466 ms, 96 rows 1.479 -> 1.229; 64 rows 0.88 vs 0.96)
    static const int mt = [] { const char* e = std::getenv("STRATA_EXL3_PF_MT"); if (!e) return -1; const int v = std::atoi(e); return v == 0 || v == 16 || v == 32 || v == 128 ? v : 64; }();
    return mt;
}
template <int MT>
void pf_launch(PfGroupArgs& a, const uint16_t* xs, uint16_t* xr, uint16_t* hr, float* y, cudaStream_t cs) {
    a.rb0[0] = 0;
    for (int i = 0; i < a.n; ++i) a.rb0[i + 1] = a.rb0[i] + (a.nr[i] + MT - 1) / MT;
    const int nrb = a.rb0[a.n];
    static const int only = [] { const char* e = std::getenv("STRATA_EXL3_PF_ONLY"); return e ? std::atoi(e) : 0; }();   // timing hook
    if (only == 0 || only == 1) pf_prep_kernel<MT><<<dim3(nrb, 2 * (a.H / 128)), 256, 0, cs>>>(a, xs, xr);
    if (only == 0 || only == 2) pf_gu_kernel<MT><<<dim3(a.FF / 128, nrb), 256, 0, cs>>>(a, xr, hr);
    if (only == 0 || only == 3) pf_down_kernel<MT><<<dim3(a.H / 128, nrb), 256, 0, cs>>>(a, hr, y);
}

// one dense matrix over many rows: xr = f16(H128(f16(x) * suh)) (fragment order), y = H128(xr . W_hat) * svh
template <int MT>
__global__ void __launch_bounds__(256) pf_dense_prep_kernel(const float* x, long x_row, int rows, const uint16_t* suh, int k,
                                                            uint16_t* xr) {
    const int r0 = blockIdx.x * MT, nrow = min(MT, rows - r0), c = blockIdx.y;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float sv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) sv[q] = h16(suh[c * 128 + lane + 32 * q]);
    const int fp = pf_fpos(lane & 15);
    for (int row = wave; row < nrow; row += 8) {
        const float* xx = x + (size_t) (r0 + row) * x_row + c * 128;
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = half_round(xx[lane + 32 * q]) * sv[q];
        fwht128_lanes(v, lane);
        uint16_t* dst = xr + (size_t) (r0 + row) * k;
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[(c * 8 + (lane + 32 * q) / 16) * 16 + fp] = pf_f16bits(v[q]);
    }
}
template <int MT, int K>
__global__ void __launch_bounds__(256) pf_dense_gemm_kernel(const uint16_t* xr, int rows, const uint32_t* tr, const uint16_t* svh,
                                                            int ki, int nj, float* y, long y_row) {
    __shared__ __attribute__((aligned(16))) uint8_t smem[kPfLdsBytes];
    float (*zs)[128] = reinterpret_cast<float (*)[128]>(smem);
    const int cb = blockIdx.x, r0 = blockIdx.y * MT, nrow = min(MT, rows - r0);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, tn = cb * 8 + wave;
    const int nmb = (nrow + 15) >> 4;   // live row blocks (the zs stage reads no rows past nrow)
    pf_f8 acc[MT / 16];
    if constexpr (MT == 64) pf_kloop_lds<K>(tr, ki, nj, tn, xr, (size_t) ki * 16, r0, nrow, lane, acc, (uint16_t*) smem);
    else pf_kloop<MT, K>(tr, ki, nj, tn, xr, (size_t) ki * 16, r0, nrow, lane, acc);
    float sdv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) sdv[q] = h16(svh[cb * 128 + lane + 32 * q]);
    const int npass = (nrow + kPfHalf - 1) / kPfHalf;
    for (int p = 0; p < npass; ++p) {
        if (p > 0) __syncthreads();
        pf_stage<MT>(zs, acc, p, nmb, wave, lane);
        __syncthreads();
        const int pr = min(kPfHalf, nrow - p * kPfHalf);
        for (int row = wave; row < pr; row += 8) {
            float v[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) v[q] = zs[row][lane + 32 * q];
            fwht128_lanes(v, lane);
            float* dst = y + (size_t) (r0 + p * kPfHalf + row) * y_row + cb * 128;
#pragma unroll
            for (int q = 0; q < 4; ++q) dst[lane + 32 * q] = v[q] * sdv[q];
        }
    }
}
}  // namespace

// the small-M WMMA GEMV (rows 2..16, K 4..6 mul1, gfx12); false: not taken (the caller runs the f32 GEMV)
bool exl3_smallm_eligible(const Exl3Mat& m, int rows) {   // (the shape conditions of exl3_smallm_gemv below)
    static const bool on = [] { const char* e = std::getenv("STRATA_EXL3_SMALLM"); return !(e != nullptr && e[0] == '0'); }();
    static const int min_rows = [] { const char* e = std::getenv("STRATA_EXL3_SMALLM_MIN"); return e ? std::max(2, std::atoi(e)) : 3; }();
    return on && rows >= min_rows && rows <= 16 && m.cb == 2 && m.frac == 0 && m.bits >= 4 && m.bits <= 6 &&
           m.layout == Exl3TrellisLayout::Native && ((uintptr_t) m.trellis & 3) == 0 && pf_device_ok() && m.nj <= 160;
}
bool exl3_smallm_gemv(const float* xh, long xh_row, int rows, const Exl3Mat& m, float* z, long z_row, cudaStream_t st) {
    static const bool on = [] { const char* e = std::getenv("STRATA_EXL3_SMALLM"); return !(e != nullptr && e[0] == '0'); }();
    // STRATA_EXL3_SMALLM_MIN (default 3): 2 rows run faster on the M-row GEMV (P8, gfx1201: out_proj 0.038 vs 0.048 ms,
    // o_proj 0.036 vs 0.047, shared down 0.0063 vs 0.0094); from 3-4 rows the WMMA tiles win
    static const int min_rows = [] { const char* e = std::getenv("STRATA_EXL3_SMALLM_MIN"); return e ? std::max(2, std::atoi(e)) : 3; }();
    if (!on || rows < min_rows || rows > 16 || m.cb != 2 || m.frac != 0 || m.bits < 4 || m.bits > 6 ||
        m.layout != Exl3TrellisLayout::Native || ((uintptr_t) m.trellis & 3) || (xh_row & 3) || !pf_device_ok() ||
        m.nj > 160)   // wide outputs: the f32 GEMV (4 rows: q_proj 0.069 vs 0.083 ms, lm_head 1.35 vs 1.50 ms)
        return false;
    const uint32_t* tr = (const uint32_t*) m.trellis;
    if (m.bits == 4) smallm_gemv_kernel<4><<<m.nj, 256, 0, st>>>(tr, xh, xh_row, rows, z, z_row, m.ki, m.nj);
    else if (m.bits == 5) smallm_gemv_kernel<5><<<m.nj, 256, 0, st>>>(tr, xh, xh_row, rows, z, z_row, m.ki, m.nj);
    else smallm_gemv_kernel<6><<<m.nj, 256, 0, st>>>(tr, xh, xh_row, rows, z, z_row, m.ki, m.nj);
    return true;
}

int exl3_prefill_group_max() { return kPfGroup; }

bool exl3_prefill_fused_supported(const core::Exl3ExpertDesc& d) {
    if (const char* e = std::getenv("STRATA_EXL3_PF_FUSED"); e != nullptr && e[0] == '0') return false;
    auto k4 = [](const core::Exl3RoleDesc& r) { return r.bits == 4 && r.cb == 2 && r.frac == 0; };
    const int H = d.gate.in(), FF = d.gate.out();
    return d.valid && k4(d.gate) && k4(d.up) && k4(d.down) && H % 128 == 0 && FF % 128 == 0 && d.up.in() == H &&
           d.up.out() == FF && d.down.in() == FF && d.down.out() == H && H <= 8192 && pf_device_ok() &&
           ((d.gate.trellis_off | d.up.trellis_off | d.down.trellis_off) & 3) == 0;
}

bool exl3_moe_prefill_group(const uint8_t* const* blobs, const int* o, const int* nr, int n, const core::Exl3ExpertDesc& d,
                            const uint16_t* xs, uint16_t* xr, uint16_t* hr, float* y, void* stream, const int32_t* row_tok) {
    if (n <= 0) return true;
    if (n > kPfGroup || !exl3_prefill_fused_supported(d)) return false;
    PfGroupArgs a{};
    a.n = n;
    a.row_tok = row_tok;
    for (int i = 0; i < n; ++i) {
        if (((uintptr_t) blobs[i] & 3) != 0 || nr[i] <= 0) return false;
        a.blob[i] = blobs[i]; a.o[i] = o[i]; a.nr[i] = nr[i];
    }
    a.g_tr = (uint32_t) d.gate.trellis_off; a.g_su = (uint32_t) d.gate.suh_off; a.g_sv = (uint32_t) d.gate.svh_off;
    a.u_tr = (uint32_t) d.up.trellis_off; a.u_su = (uint32_t) d.up.suh_off; a.u_sv = (uint32_t) d.up.svh_off;
    a.d_tr = (uint32_t) d.down.trellis_off; a.d_su = (uint32_t) d.down.suh_off; a.d_sv = (uint32_t) d.down.svh_off;
    a.H = d.gate.in(); a.FF = d.gate.out();
    cudaStream_t cs = (cudaStream_t) stream;
    int mt = pf_mt();
    if (mt < 0) {
        long rows_all = 0;
        for (int i = 0; i < n; ++i) rows_all += nr[i];
        mt = n > 0 && rows_all > 72L * n ? 128 : 64;
    }
    if (mt == 0) {
        int max_rows = 0;
        for (int i = 0; i < n; ++i) max_rows = std::max(max_rows, nr[i]);
        mt = max_rows <= 16 ? 16 : max_rows <= 32 ? 32 : 64;
    }
    if (mt == 16) pf_launch<16>(a, xs, xr, hr, y, cs);
    else if (mt == 32) pf_launch<32>(a, xs, xr, hr, y, cs);
    else if (mt == 64) pf_launch<64>(a, xs, xr, hr, y, cs);
    else pf_launch<128>(a, xs, xr, hr, y, cs);
    return cudaPeekAtLastError() == cudaSuccess;
}


bool exl3_dense_wmma_supported(const Exl3Mat& m) {
    if (const char* e = std::getenv("STRATA_EXL3_PF_FUSED"); e != nullptr && e[0] == '0') return false;
    return m.bits >= 4 && m.bits <= 6 && m.cb == 2 && m.frac == 0 && m.layout == Exl3TrellisLayout::Native && m.ki % 8 == 0 && m.nj % 8 == 0 &&
           ((uintptr_t) m.trellis & 3) == 0 && pf_device_ok();
}

bool exl3_dense_wmma_f32(const float* x, long x_row, int rows, const Exl3Mat& m, float* y, long y_row, uint16_t* xr,
                         void* stream) {
    if (rows <= 0) return true;
    if (!exl3_dense_wmma_supported(m)) return false;
    cudaStream_t cs = (cudaStream_t) stream;
    constexpr int MT = 64;
    const int nrb = (rows + MT - 1) / MT;
    pf_dense_prep_kernel<MT><<<dim3(nrb, m.ki / 8), 256, 0, cs>>>(x, x_row, rows, m.suh, m.in(), xr);
    const dim3 grid(m.nj / 8, nrb);
    const uint32_t* tr = (const uint32_t*) m.trellis;
    if (m.bits == 4) pf_dense_gemm_kernel<MT, 4><<<grid, 256, 0, cs>>>(xr, rows, tr, m.svh, m.ki, m.nj, y, y_row);
    else if (m.bits == 5) pf_dense_gemm_kernel<MT, 5><<<grid, 256, 0, cs>>>(xr, rows, tr, m.svh, m.ki, m.nj, y, y_row);
    else pf_dense_gemm_kernel<MT, 6><<<grid, 256, 0, cs>>>(xr, rows, tr, m.svh, m.ki, m.nj, y, y_row);
    return cudaPeekAtLastError() == cudaSuccess;
}
#else
// CUDA arm: this whole section is the gfx12 WMMA prompt path (clang ext-vector types + AMDGCN builtins).  Every host
// gate answers false here, so the engine keeps the portable f32 GEMV and exl3_reconstruct_f16 it used before this
// translation unit could be compiled for CUDA at all; exl3_prefill_group_max keeps its 64-entry group bound, which
// prefill uses for buffer sizing before it asks exl3_prefill_fused_supported.
bool exl3_smallm_eligible(const Exl3Mat&, int) { return false; }
bool exl3_smallm_gemv(const float*, long, int, const Exl3Mat&, float*, long, cudaStream_t) { return false; }
int exl3_prefill_group_max() { return 64; }
bool exl3_prefill_fused_supported(const core::Exl3ExpertDesc&) { return false; }
bool exl3_moe_prefill_group(const uint8_t* const*, const int*, const int*, int, const core::Exl3ExpertDesc&,
                            const uint16_t*, uint16_t*, uint16_t*, float*, void*, const int32_t*) { return false; }
bool exl3_dense_wmma_supported(const Exl3Mat&) { return false; }
bool exl3_dense_wmma_f32(const float*, long, int, const Exl3Mat&, float*, long, uint16_t*, void*) { return false; }
#endif

}  // namespace strata::kernels
