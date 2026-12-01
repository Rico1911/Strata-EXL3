// src/kernels/cpu/exl3_expert.cpp - EXL3 routed-expert FFN from the canonical blob (correctness path).
//
// Uses the verified scalar codec (exl3.hpp).  Part of the Strata PR20 EXL3 weight-format port; the
// blob layout is core/exl3_format.hpp.  No requantization, no separate cache.  EXL3-PORT-GUIDE.md.
#include "strata/kernels/cpu/exl3_expert.hpp"
#include "strata/kernels/cpu/exl3.hpp"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define STRATA_EXL3_X86 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define STRATA_EXL3_AVX2_FN   // (MSVC emits the AVX2/FMA/F16C intrinsics without a target attribute; the CUDA build's host compiler)
#else
#define STRATA_EXL3_AVX2_FN __attribute__((target("avx2,fma,f16c")))
#endif
#endif

namespace strata::kernels::cpu {
namespace {

float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1F, man = h & 0x3FF, f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; --exp; } man &= 0x3FF;
               f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 0x1F) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float out; std::memcpy(&out, &f, 4); return out;
}

uint16_t f2h(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u, absu = u & 0x7FFFFFFFu;
    if (absu >= 0x7F800000u) return (uint16_t)(sign | (absu > 0x7F800000u ? 0x7E00u : 0x7C00u));
    int e = (int)((u >> 23) & 0xFF) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u; uint32_t shift = 14 - (uint32_t)e;
        uint32_t h = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return (uint16_t)(sign | h);
}

struct RolePtrs { const uint16_t* trellis; const uint16_t* suh; const uint16_t* svh; };

RolePtrs role_ptrs(const uint8_t* blob, const strata::core::Exl3RoleDesc& r) {
    return { (const uint16_t*)(blob + r.trellis_off),
             (const uint16_t*)(blob + r.suh_off),
             (const uint16_t*)(blob + r.svh_off) };
}

void gemv(const strata::core::Exl3RoleDesc& r, const RolePtrs& p, const uint16_t* x16,
          int nt, float* y) {
    exl3_folded_gemv(p.trellis, r.ki, r.nj, r.bits, (Exl3Codebook)r.cb, p.suh, p.svh,
                     x16, nt, y, r.frac);
}

float silu(float g) { return g / (1.0f + std::exp(-g)); }

// gate/up intermediate h = silu(gate) * up, full [nt, FF].
bool gu_full(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob,
             const float* x, int nt, std::vector<float>& h) {
    const int H = d.gate.in(), FF = d.gate.out();
    if (!d.valid || H != d.up.in() || FF != d.up.out() || d.down.in() != FF || d.down.out() != H)
        return false;
    std::vector<uint16_t> x16((size_t)nt * H);
    for (size_t i = 0; i < x16.size(); ++i) x16[i] = f2h(x[i]);
    std::vector<float> gy((size_t)nt * FF), uy((size_t)nt * FF);
    gemv(d.gate, role_ptrs(blob, d.gate), x16.data(), nt, gy.data());
    gemv(d.up, role_ptrs(blob, d.up), x16.data(), nt, uy.data());
    h.resize((size_t)nt * FF);
    for (size_t i = 0; i < h.size(); ++i) h[i] = silu(gy[i]) * uy[i];
    return true;
}

bool down_full(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob,
               const std::vector<float>& h, int nt, float* out) {
    const int FF = d.down.in(), H = d.down.out();
    std::vector<uint16_t> h16((size_t)nt * FF);
    for (size_t i = 0; i < h16.size(); ++i) h16[i] = f2h(h[i]);
    gemv(d.down, role_ptrs(blob, d.down), h16.data(), nt, out);
    return true;
}

// ---- the fused CPU path: no W_hat is materialized.  Same rounding boundaries as the reference above
// (x -> fp16 -> * suh in f32 -> H128 -> sum xh * W_hat in f32 -> H128 -> * svh; h = silu(g) * u -> fp16), only
// the f32 summation order differs (tile-major instead of row-major; butterfly instead of matrix Hadamard).

// codebook value of every 16-bit window, as the float of the reference's fp16 (one table per codebook)
const float* float_lut(int cb) {
    struct Luts {
        std::vector<float> l[3];
        Luts() {
            std::vector<uint16_t> h(1u << 16);
            for (int c = 0; c < 3; ++c) {
                exl3_codebook_lut((Exl3Codebook) c, h.data());
                l[c].resize(1u << 16);
                for (size_t i = 0; i < h.size(); ++i) l[c][i] = h2f(h[i]);
            }
        }
    };
    static const Luts luts;   // magic static: built once, thread-safe
    return luts.l[cb].data();
}

void had128_inplace(float* v, int n) {   // normalized 128-blocks, natural-order Sylvester butterfly
    for (int b = 0; b < n; b += 128) {
        float* x = v + b;
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) { const float a = x[j], c = x[j + h]; x[j] = a + c; x[j + h] = a - c; }
        for (int i = 0; i < 128; ++i) x[i] *= 0.08838834764831844055f;
    }
}

// position p of a tile -> (row, col) of W_hat (tensor_core_perm)
struct TilePerm { uint8_t r[256], c[256]; TilePerm() {
    for (int p = 0; p < 256; ++p) {
        const int t = p / 8, j = p % 8, r0 = (t % 4) * 2, c0 = t / 4;
        static const int dr[4] = {0, 1, 8, 9};
        r[p] = (uint8_t) (r0 + dr[j % 4]); c[p] = (uint8_t) (c0 + 8 * (j / 4));
    } } };
const TilePerm& tile_perm() { static const TilePerm tp; return tp; }

// z[j] = sum_i xh[i] * W_hat[i][j]  (W_hat decoded tile by tile; integer K only)
// per position: the two ring words its 16-bit window spans and the shift (the same for every tile of a K)
struct WinPlan { uint8_t i0[256], i1[256], s1[256]; };
const WinPlan& win_plan(int K) {
    struct Plans { WinPlan p[9]; Plans() {
        for (int k = 1; k <= 8; ++k) {
            const int nw = 8 * k, ring = 256 * k;
            for (int v = 0; v < 256; ++v) {
                const int b0 = (v + 1) * k - 16 + ring, i0 = b0 >> 5, i1 = (b0 + 15) >> 5;
                p[k].i0[v] = (uint8_t) (i0 % nw); p[k].i1[v] = (uint8_t) (i1 % nw);
                p[k].s1[v] = (uint8_t) ((i1 + 1) * 32 - (b0 + 16));
            }
        } } };
    static const Plans plans;
    return plans.p[K];
}

// z[tn*16 + c] for tile columns [tn0, tn1) (z is the full-width row; other columns untouched)
void fused_gemv(const uint16_t* trellis, int ki, int nj, int K, const float* lut, const float* xh, float* z,
                int tn0 = 0, int tn1 = -1) {
    const TilePerm& tp = tile_perm();
    const WinPlan& wp = win_plan(K);
    const int words16 = 16 * K;
    if (tn1 < 0) tn1 = nj;
    float acc[16];
    for (int tn = tn0; tn < tn1; ++tn) {
        for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
        for (int tk = 0; tk < ki; ++tk) {
            const uint32_t* p32 = (const uint32_t*) (trellis + ((size_t) tk * nj + tn) * words16);
            const float* xr = xh + tk * 16;
            for (int p = 0; p < 256; ++p) {
                const uint64_t m = ((uint64_t) p32[wp.i0[p]] << 32) | (uint64_t) p32[wp.i1[p]];
                acc[tp.c[p]] += lut[(uint32_t) (m >> wp.s1[p]) & 0xFFFFu] * xr[tp.r[p]];
            }
        }
        for (int c = 0; c < 16; ++c) z[tn * 16 + c] = acc[c];
    }
}

#if defined(STRATA_EXL3_X86)
bool cpu_avx2() {
    static const bool on = [] {
        if (const char* e = std::getenv("STRATA_EXL3_CPU_AVX2"); e != nullptr && *e == '0') return false;
#if defined(_MSC_VER) && !defined(__clang__)
        int r1[4] = {}, r7[4] = {};
        __cpuid(r1, 1);
        __cpuidex(r7, 7, 0);
        const bool fma = (r1[2] >> 12) & 1, f16c = (r1[2] >> 29) & 1, osx = (r1[2] >> 27) & 1, avx2 = (r7[1] >> 5) & 1;
        return osx && (_xgetbv(0) & 6) == 6 && avx2 && fma && f16c;
#else
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#endif
    }();
    return on;
}

// K = 4, mul1: the tile's ring is 32 words; position v = 8j + t is the 16-bit window that ends at nibble v, i.e.
// (w[j-1]:w[j] >> (28 - 4t)) & 0xFFFF; its value is the reference codec's f16(fma(1024 + bytesum(win * 0x83DCD12D),
// h(0x1EEE), h(0xC931))) (decode_window), computed for 8 positions at once.  tensor_core_perm: position 8j + t sits
// at row (j%4)*2 + {0,1,8,9}[t%4], column j/4 + 8*(t/4).  Same values as the LUT path; f32 sums in another order.
// M rows (M <= 4) over one decode: each row's sums in exactly the single-row order (two accumulators by tk parity,
// the same lane reduction), so a row's result does not depend on which rows share its expert
template <int M>
STRATA_EXL3_AVX2_FN
void gemv_k4_mul1_avx2_m(const uint16_t* trellis, int ki, int nj, const float* const* xh, float* const* z, int tn0, int tn1) {
    thread_local std::vector<float> xpv;   // [row][tk][q = j%4][8]: x rows r0+{0,1,8,9} twice
    xpv.resize((size_t) M * ki * 32);
    for (int r = 0; r < M; ++r)
        for (int tk = 0; tk < ki; ++tk)
            for (int q = 0; q < 4; ++q) {
                const float* xr = xh[r] + tk * 16 + q * 2;
                float* o = xpv.data() + (size_t) r * ki * 32 + ((size_t) tk * 4 + q) * 8;
                o[0] = o[4] = xr[0]; o[1] = o[5] = xr[1]; o[2] = o[6] = xr[8]; o[3] = o[7] = xr[9];
            }
    const __m256i S = _mm256_setr_epi32(28, 24, 20, 16, 12, 8, 4, 0);
    const __m256i S2 = _mm256_setr_epi32(4, 8, 12, 16, 20, 24, 28, 32);
    const __m256i mask = _mm256_set1_epi32(0xFFFF), mulc = _mm256_set1_epi32((int) 0x83DCD12Du);
    const __m256i ones8 = _mm256_set1_epi8(1), ones16 = _mm256_set1_epi16(1), off = _mm256_set1_epi32(1024);
    const __m256 inv = _mm256_set1_ps(h2f(0x1EEEu)), bias = _mm256_set1_ps(h2f(0xC931u));
    const size_t tstride = (size_t) nj * 32;   // uint32 words between tk rows
    const size_t rstride = (size_t) ki * 32;   // floats between rows of xpv
    for (int tn = tn0; tn < tn1; ++tn) {
        float col[M][16] = {};
        const uint32_t* base = (const uint32_t*) (trellis + (size_t) tn * 64);
        for (int j = 0; j < 32; ++j) {
            const int jp = (j + 31) & 31, q = j & 3, c0 = j >> 2;
            __m256 acc0[M], acc1[M];
            for (int r = 0; r < M; ++r) { acc0[r] = _mm256_setzero_ps(); acc1[r] = _mm256_setzero_ps(); }
            const uint32_t* pw = base;
            const float* px = xpv.data() + (size_t) q * 8;
            int tk = 0;
            for (; tk + 1 < ki; tk += 2, pw += 2 * tstride, px += 64) {
                const __m256i wa = _mm256_or_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) pw[j]), S),
                                                   _mm256_sllv_epi32(_mm256_set1_epi32((int) pw[jp]), S2));
                const __m256i wb = _mm256_or_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) pw[tstride + j]), S),
                                                   _mm256_sllv_epi32(_mm256_set1_epi32((int) pw[tstride + jp]), S2));
                const __m256i xa = _mm256_mullo_epi32(_mm256_and_si256(wa, mask), mulc);
                const __m256i xb = _mm256_mullo_epi32(_mm256_and_si256(wb, mask), mulc);
                const __m256i ba = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(xa, ones8), ones16), off);
                const __m256i bb = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(xb, ones8), ones16), off);
                const __m256 va = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_fmadd_ps(_mm256_cvtepi32_ps(ba), inv, bias),
                                                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                const __m256 vb = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_fmadd_ps(_mm256_cvtepi32_ps(bb), inv, bias),
                                                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                for (int r = 0; r < M; ++r) {
                    acc0[r] = _mm256_fmadd_ps(va, _mm256_loadu_ps(px + r * rstride), acc0[r]);
                    acc1[r] = _mm256_fmadd_ps(vb, _mm256_loadu_ps(px + r * rstride + 32), acc1[r]);
                }
            }
            for (; tk < ki; ++tk, pw += tstride, px += 32) {
                const __m256i wa = _mm256_or_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) pw[j]), S),
                                                   _mm256_sllv_epi32(_mm256_set1_epi32((int) pw[jp]), S2));
                const __m256i xa = _mm256_mullo_epi32(_mm256_and_si256(wa, mask), mulc);
                const __m256i ba = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(xa, ones8), ones16), off);
                const __m256 va = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_fmadd_ps(_mm256_cvtepi32_ps(ba), inv, bias),
                                                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                for (int r = 0; r < M; ++r) acc0[r] = _mm256_fmadd_ps(va, _mm256_loadu_ps(px + r * rstride), acc0[r]);
            }
            for (int r = 0; r < M; ++r) {
                alignas(32) float av[8];
                _mm256_store_ps(av, _mm256_add_ps(acc0[r], acc1[r]));
                col[r][c0] += (av[0] + av[1]) + (av[2] + av[3]);
                col[r][c0 + 8] += (av[4] + av[5]) + (av[6] + av[7]);
            }
        }
        for (int r = 0; r < M; ++r)
            for (int c = 0; c < 16; ++c) z[r][tn * 16 + c] = col[r][c];
    }
}
void gemv_k4_mul1_avx2(const uint16_t* trellis, int ki, int nj, const float* xh, float* z, int tn0, int tn1) {
    const float* xs[1] = {xh};
    float* zs[1] = {z};
    gemv_k4_mul1_avx2_m<1>(trellis, ki, nj, xs, zs, tn0, tn1);
}
#endif

// the fused GEMV of one role: the AVX2 path for K4 mul1 (the Flash-Next experts), the LUT path otherwise
void role_gemv(const uint16_t* trellis, int ki, int nj, int K, int cb, const float* xh, float* z, int tn0 = 0, int tn1 = -1) {
    if (tn1 < 0) tn1 = nj;
#if defined(STRATA_EXL3_X86)
    if (K == 4 && cb == 2 && cpu_avx2()) { gemv_k4_mul1_avx2(trellis, ki, nj, xh, z, tn0, tn1); return; }
#endif
    fused_gemv(trellis, ki, nj, K, float_lut(cb), xh, z, tn0, tn1);
}

// m rows (<= 4) of one role over one decode (the AVX2 path), else row by row
void role_gemv_rows(int m, const uint16_t* trellis, int ki, int nj, int K, int cb, const float* const* xh, float* const* z,
                    int tn0, int tn1) {
#if defined(STRATA_EXL3_X86)
    if (K == 4 && cb == 2 && cpu_avx2()) {
        switch (m) {
            case 1: gemv_k4_mul1_avx2_m<1>(trellis, ki, nj, xh, z, tn0, tn1); return;
            case 2: gemv_k4_mul1_avx2_m<2>(trellis, ki, nj, xh, z, tn0, tn1); return;
            case 3: gemv_k4_mul1_avx2_m<3>(trellis, ki, nj, xh, z, tn0, tn1); return;
            case 4: gemv_k4_mul1_avx2_m<4>(trellis, ki, nj, xh, z, tn0, tn1); return;
            default: break;
        }
    }
#endif
    for (int r = 0; r < m; ++r) role_gemv(trellis, ki, nj, K, cb, xh[r], z[r], tn0, tn1);
}

// y = H(W (H(f16(x) * suh))) * svh, one row
void fused_linear(const strata::core::Exl3RoleDesc& r, const uint8_t* blob, const float* x_rounded, float* y,
                  std::vector<float>& xh) {
    const RolePtrs p = role_ptrs(blob, r);
    const int k = r.in(), n = r.out();
    xh.resize((size_t) k);
    for (int i = 0; i < k; ++i) xh[(size_t) i] = x_rounded[i] * h2f(p.suh[i]);
    had128_inplace(xh.data(), k);
    role_gemv(p.trellis, r.ki, r.nj, r.bits, r.cb, xh.data(), y);
    had128_inplace(y, n);
    for (int j = 0; j < n; ++j) y[j] *= h2f(p.svh[j]);
}

bool cpu_ref() {
    static const bool on = [] { const char* e = std::getenv("STRATA_EXL3_CPU_REF"); return e && *e == '1'; }();
    return on;
}

bool ffn_fused(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* x, int nt, float* out) {
    const int H = d.gate.in(), FF = d.gate.out();
    if (!d.valid || H != d.up.in() || FF != d.up.out() || d.down.in() != FF || d.down.out() != H ||
        d.gate.frac || d.up.frac || d.down.frac) return false;
    thread_local std::vector<float> xr, xh, g, u, h;
    xr.resize((size_t) H); g.resize((size_t) FF); u.resize((size_t) FF); h.resize((size_t) FF);
    for (int t = 0; t < nt; ++t) {
        const float* xt = x + (size_t) t * H;
        for (int i = 0; i < H; ++i) xr[(size_t) i] = h2f(f2h(xt[i]));
        fused_linear(d.gate, blob, xr.data(), g.data(), xh);
        fused_linear(d.up, blob, xr.data(), u.data(), xh);
        for (int i = 0; i < FF; ++i) h[(size_t) i] = h2f(f2h(silu(g[(size_t) i]) * u[(size_t) i]));
        fused_linear(d.down, blob, h.data(), out + (size_t) t * H, xh);
    }
    return true;
}

// xh = H(f16(x) * suh) for one role and one row (prescale for the block entries below)
void prescale(const strata::core::Exl3RoleDesc& r, const uint8_t* blob, const float* x_rounded, float* xh) {
    const RolePtrs p = role_ptrs(blob, r);
    const int k = r.in();
    for (int i = 0; i < k; ++i) xh[i] = x_rounded[i] * h2f(p.suh[i]);
    had128_inplace(xh, k);
}

}  // namespace

bool exl3_gu_block(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* x, int b, float* h) {
    const int H = d.gate.in(), FF = d.gate.out();
    if (!d.valid || d.gate.frac || d.up.frac || b < 0 || b * 128 >= FF) return false;
    thread_local std::vector<float> xr, xh, g, u;
    xr.resize((size_t) H); xh.resize((size_t) H); g.resize((size_t) FF); u.resize((size_t) FF);
    for (int i = 0; i < H; ++i) xr[(size_t) i] = h2f(f2h(x[i]));
    const int tn0 = b * 8, tn1 = tn0 + 8;
    const RolePtrs pg = role_ptrs(blob, d.gate), pu = role_ptrs(blob, d.up);
    prescale(d.gate, blob, xr.data(), xh.data());
    role_gemv(pg.trellis, d.gate.ki, d.gate.nj, d.gate.bits, d.gate.cb, xh.data(), g.data(), tn0, tn1);
    prescale(d.up, blob, xr.data(), xh.data());
    role_gemv(pu.trellis, d.up.ki, d.up.nj, d.up.bits, d.up.cb, xh.data(), u.data(), tn0, tn1);
    float* gb = g.data() + b * 128;
    float* ub = u.data() + b * 128;
    had128_inplace(gb, 128);
    had128_inplace(ub, 128);
    for (int i = 0; i < 128; ++i) {
        const float gv = gb[i] * h2f(pg.svh[b * 128 + i]), uv = ub[i] * h2f(pu.svh[b * 128 + i]);
        h[b * 128 + i] = h2f(f2h(silu(gv) * uv));
    }
    return true;
}

// one role's (0 gate, 1 up) 128-column block b, after its output Hadamard and svh: raw[b*128 .. +128)
bool exl3_role_block(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* x, int role, int b, float* raw) {
    const int H = d.gate.in(), FF = d.gate.out();
    const strata::core::Exl3RoleDesc& r = role == 0 ? d.gate : d.up;
    if (!d.valid || r.frac || b < 0 || b * 128 >= FF || role < 0 || role > 1) return false;
    thread_local std::vector<float> xr, xh, z;
    xr.resize((size_t) H); xh.resize((size_t) H); z.resize((size_t) FF);
    for (int i = 0; i < H; ++i) xr[(size_t) i] = h2f(f2h(x[i]));
    const RolePtrs p = role_ptrs(blob, r);
    prescale(r, blob, xr.data(), xh.data());
    role_gemv(p.trellis, r.ki, r.nj, r.bits, r.cb, xh.data(), z.data(), b * 8, b * 8 + 8);
    float* zb = z.data() + b * 128;
    had128_inplace(zb, 128);
    for (int i = 0; i < 128; ++i) raw[b * 128 + i] = zb[i] * h2f(p.svh[b * 128 + i]);
    return true;
}

// m rows (<= 4) sharing the expert: one decode for all of them, each row's values as exl3_role_block's
bool exl3_role_block_rows(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* const* x, int m, int role, int b,
                          float* const* raw) {
    const int H = d.gate.in(), FF = d.gate.out();
    const strata::core::Exl3RoleDesc& r = role == 0 ? d.gate : d.up;
    if (!d.valid || r.frac || b < 0 || b * 128 >= FF || role < 0 || role > 1 || m < 1 || m > 4) return false;
    thread_local std::vector<float> xr, xh, z;
    xr.resize((size_t) H); xh.resize((size_t) 4 * H); z.resize((size_t) 4 * FF);
    const RolePtrs p = role_ptrs(blob, r);
    const float* xs[4];
    float* zs[4];
    for (int i = 0; i < m; ++i) {
        for (int k = 0; k < H; ++k) xr[(size_t) k] = h2f(f2h(x[i][k]));
        prescale(r, blob, xr.data(), xh.data() + (size_t) i * H);
        xs[i] = xh.data() + (size_t) i * H;
        zs[i] = z.data() + (size_t) i * FF;
    }
    role_gemv_rows(m, p.trellis, r.ki, r.nj, r.bits, r.cb, xs, zs, b * 8, b * 8 + 8);
    for (int i = 0; i < m; ++i) {
        float* zb = zs[i] + b * 128;
        had128_inplace(zb, 128);
        for (int k = 0; k < 128; ++k) raw[i][b * 128 + k] = zb[k] * h2f(p.svh[b * 128 + k]);
    }
    return true;
}
bool exl3_down_block_gu_rows(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* const* g,
                             const float* const* u, int m, int b, float* const* out) {
    const int FF = d.down.in(), H = d.down.out();
    if (!d.valid || d.down.frac || b < 0 || b * 128 >= H || m < 1 || m > 4) return false;
    thread_local std::vector<float> h, xh, z;
    h.resize((size_t) FF); xh.resize((size_t) 4 * FF); z.resize((size_t) 4 * H);
    const RolePtrs p = role_ptrs(blob, d.down);
    const float* xs[4];
    float* zs[4];
    for (int i = 0; i < m; ++i) {
        for (int k = 0; k < FF; ++k) h[(size_t) k] = h2f(f2h(silu(g[i][k]) * u[i][k]));
        prescale(d.down, blob, h.data(), xh.data() + (size_t) i * FF);
        xs[i] = xh.data() + (size_t) i * FF;
        zs[i] = z.data() + (size_t) i * H;
    }
    role_gemv_rows(m, p.trellis, d.down.ki, d.down.nj, d.down.bits, d.down.cb, xs, zs, b * 8, b * 8 + 8);
    for (int i = 0; i < m; ++i) {
        float* zb = zs[i] + b * 128;
        had128_inplace(zb, 128);
        for (int k = 0; k < 128; ++k) out[i][b * 128 + k] = zb[k] * h2f(p.svh[b * 128 + k]);
    }
    return true;
}

// down block b from the two roles' raw outputs: h = f16(silu(g) * u) (as exl3_gu_block), then exl3_down_block
bool exl3_down_block_gu(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* g, const float* u, int b,
                        float* out) {
    const int FF = d.down.in();
    thread_local std::vector<float> h;
    h.resize((size_t) FF);
    for (int i = 0; i < FF; ++i) h[(size_t) i] = h2f(f2h(silu(g[i]) * u[i]));
    return exl3_down_block(d, blob, h.data(), b, out);
}

// test hook: the AVX2 K4-mul1 GEMV against the LUT path on one role (max |diff| and max |value|); -1 if no AVX2 path
double exl3_cpu_gemv_check(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* xh, double* vmax) {
#if defined(STRATA_EXL3_X86)
    const strata::core::Exl3RoleDesc& r = d.gate;
    if (r.bits != 4 || r.cb != 2 || !cpu_avx2()) return -1.0;
    const RolePtrs p = role_ptrs(blob, r);
    std::vector<float> a((size_t) r.out()), b((size_t) r.out());
    gemv_k4_mul1_avx2(p.trellis, r.ki, r.nj, xh, a.data(), 0, r.nj);
    fused_gemv(p.trellis, r.ki, r.nj, 4, float_lut(2), xh, b.data(), 0, r.nj);
    double md = 0, mv = 0;
    for (size_t i = 0; i < a.size(); ++i) { md = std::max(md, (double) std::fabs(a[i] - b[i])); mv = std::max(mv, (double) std::fabs(b[i])); }
    if (vmax) *vmax = mv;
    return md;
#else
    (void) d; (void) blob; (void) xh; (void) vmax; return -1.0;
#endif
}

bool exl3_down_block(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* h, int b, float* out) {
    const int FF = d.down.in(), H = d.down.out();
    if (!d.valid || d.down.frac || b < 0 || b * 128 >= H) return false;
    thread_local std::vector<float> xh, z;
    xh.resize((size_t) FF); z.resize((size_t) H);
    prescale(d.down, blob, h, xh.data());   // h is already fp16-rounded
    const RolePtrs p = role_ptrs(blob, d.down);
    role_gemv(p.trellis, d.down.ki, d.down.nj, d.down.bits, d.down.cb, xh.data(), z.data(), b * 8, b * 8 + 8);
    float* zb = z.data() + b * 128;
    had128_inplace(zb, 128);
    for (int i = 0; i < 128; ++i) out[b * 128 + i] = zb[i] * h2f(p.svh[b * 128 + i]);
    return true;
}

bool exl3_expert_ffn(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob,
                     const float* x, int nt, float* out) {
    if (!cpu_ref() && ffn_fused(d, blob, x, nt, out)) return true;
    std::vector<float> h;
    if (!gu_full(d, blob, x, nt, h)) return false;
    return down_full(d, blob, h, nt, out);
}

bool exl3_expert_ffn_reference(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob,
                               const float* x, int nt, float* out) {
    std::vector<float> h;
    if (!gu_full(d, blob, x, nt, h)) return false;
    return down_full(d, blob, h, nt, out);
}

bool exl3_gu_rows(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob,
                  const float* x, int nt, float* ff, int r0, int r1) {
    const int FF = d.gate.out();
    if (r0 < 0 || r1 > FF || r0 > r1) return false;
    std::vector<float> h;
    if (!gu_full(d, blob, x, nt, h)) return false;
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) ff[(size_t)t * FF + r] = h[(size_t)t * FF + r];
    return true;
}

bool exl3_down_rows(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob,
                    const float* h, int nt, float* out, int r0, int r1) {
    const int FF = d.down.in(), H = d.down.out();
    if (r0 < 0 || r1 > H || r0 > r1) return false;
    std::vector<float> hv((size_t)nt * FF);
    std::memcpy(hv.data(), h, hv.size() * sizeof(float));
    std::vector<float> full((size_t)nt * H);
    if (!down_full(d, blob, hv, nt, full.data())) return false;
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) out[(size_t)t * H + r] = full[(size_t)t * H + r];
    return true;
}

}  // namespace strata::kernels::cpu