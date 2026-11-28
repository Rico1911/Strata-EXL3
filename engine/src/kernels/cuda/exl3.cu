// src/kernels/cuda/exl3.cu - GPU EXL3 kernels for the Strata engine (HIP/CUDA via hip_compat).
//
// The decode math mirrors the verified scalar codec (src/kernels/cpu/exl3.cpp) bit-for-bit; checked
// on gfx1201 (tests/exl3_gpu_parity, rel 6.6e-7 on both R9700).  Correctness path before RDNA4 WMMA
// optimization.  Part of the Strata PR20 EXL3 port (EXL3-PORT-GUIDE.md); Exl3Mat ABI from the
// Strata-EXL3 fork (MIT).  Compiled with -ffp-contract=off so f32 roundings match the CPU reference.
#include "strata/kernels/exl3.hpp"

#if defined(STRATA_USE_HIP)
#include "strata/hip_compat/cuda_runtime.h"
#else
#include <cuda_runtime.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>

namespace strata::kernels {
namespace {

__device__ __host__ float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1F, man = h & 0x3FF, f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; --exp; } man &= 0x3FF;
               f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 0x1F) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float out; memcpy(&out, &f, 4); return out;
}
__device__ __host__ uint16_t f2h(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u, absu = u & 0x7FFFFFFFu;
    if (absu >= 0x7F800000u) return (uint16_t)(sign | (absu > 0x7F800000u ? 0x7E00u : 0x7C00u));
    int e = (int)((u >> 23) & 0xFF) - 127 + 15; uint32_t m = u & 0x7FFFFFu;
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u; uint32_t shift = 14 - (uint32_t)e, h = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h; return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h; return (uint16_t)(sign | h);
}
__device__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c, uint32_t imm) {
    uint32_t r = 0;
    for (int i = 0; i < 8; ++i) {
        uint32_t t = ((imm >> i) & 1) ? ~0u : 0u;
        r |= t & ((i & 4) ? a : ~a) & ((i & 2) ? b : ~b) & ((i & 1) ? c : ~c);
    }
    return r;
}
__device__ uint16_t decode_window(int cb, uint16_t w) {
    uint32_t x = w;
    if (cb == 2) {
        x *= 0x83DCD12Du;
        uint32_t s = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF) + 0x6400u;
        return f2h(fmaf(h2f((uint16_t)(s & 0xFFFF)), h2f(0x1EEEu), h2f(0xC931u)));
    }
    if (cb == 1) x *= 0xCBAC1FEDu; else x = x * 89226354u + 64248484u;
    x = lop3(x, 0x8FFF8FFFu, 0x3B603B60u, 0x6Au);
    return f2h(h2f((uint16_t)(x & 0xFFFF)) + h2f((uint16_t)(x >> 16)));
}
__device__ int window_end(int v, int bits, int frac) {
    if (frac == 0) return (v + 1) * bits;
    const int m = v & 15; return (v >> 4) * (16 * bits + 8) + bits * (m + 1) + ((m + 1) >> 1);
}
__device__ uint16_t window16(const uint16_t* words, int nwords, int bits, int frac, int v) {
    const uint32_t* p32 = (const uint32_t*)words;
    const int nw = nwords / 2, b0 = window_end(v, bits, frac) - 16 + nwords * 16, b2 = b0 + 16;
    const int i0r = b0 >> 5, i1r = (b2 - 1) >> 5, s1 = (i1r + 1) * 32 - b2;
    const uint64_t m = ((uint64_t)p32[i0r % nw] << 32) | (uint64_t)p32[i1r % nw];
    return (uint16_t)((m >> s1) & 0xFFFF);
}
__device__ int perm_idx(int j) {
    const int t = j / 8, jj = j % 8, r0 = (t % 4) * 2, c0 = t / 4;
    const int r = r0 + ((jj % 4) == 0 ? 0 : (jj % 4) == 1 ? 1 : (jj % 4) == 2 ? 8 : 9);
    const int c = c0 + (jj / 4) * 8;
    return r * 16 + c;
}

__global__ void decode_kernel(const uint16_t* trellis, int ki, int nj, int bits, int frac, int cb,
                              uint16_t* what) {
    const int tile = blockIdx.x, tk = tile / nj, tn = tile % nj;
    const int words = 16 * bits + 8 * frac, j = threadIdx.x;
    const uint16_t v = decode_window(cb, window16(trellis + (size_t)tile * words, words, bits, frac, j));
    const int p = perm_idx(j), r = p / 16, c = p % 16, n = nj * 16;
    what[(size_t)(tk * 16 + r) * n + tn * 16 + c] = v;
}

// normalized 128-block Hadamard on v[tokens][n]; one block per (token, 128-block).
__global__ void had_kernel(float* v, int n, int tokens) {
    const int nb = n / 128;
    const int t = blockIdx.x / nb, b = (blockIdx.x % nb) * 128;
    float* row = v + (size_t)t * n + b;
    __shared__ float x[128];
    const int tid = threadIdx.x;
    if (tid < 128) x[tid] = row[tid];
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1) {
        if (tid < 64) {
            const int i = (tid / h) * (2 * h) + (tid % h);
            const float a = x[i], bb = x[i + h];
            x[i] = a + bb; x[i + h] = a - bb;
        }
        __syncthreads();
    }
    if (tid < 128) row[tid] = x[tid] * 0.08838834764831844055f;
}

// y[t][j] = sum_i xh[t][i] * W_hat[i][j]; one thread per (t, j), sequential i (CPU order).
__global__ void gemv_kernel(const uint16_t* what, const float* xh, int k, int n, int tokens, float* y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = idx / n, j = idx % n;
    if (t >= tokens) return;
    const float* xr = xh + (size_t)t * k;
    float acc = 0;
    for (int i = 0; i < k; ++i) acc += xr[i] * h2f(what[(size_t)i * n + j]);
    y[(size_t)t * n + j] = acc;
}

__global__ void f32_to_f16_kernel(const float* src, uint16_t* dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2h(src[i]);
}
// xh[t][i] = h2f(x16[t][i]) * h2f(suh[i])
__global__ void prescale_kernel(const uint16_t* x16, const uint16_t* suh, int k, int tokens, float* xh) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = idx / k, i = idx % k;
    if (t >= tokens) return;
    xh[(size_t)t * k + i] = h2f(x16[(size_t)t * k + i]) * h2f(suh[i]);
}
__global__ void postscale_kernel(float* y, const uint16_t* svh, int n, int tokens) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = idx / n, j = idx % n;
    if (t >= tokens) return;
    y[(size_t)t * n + j] *= h2f(svh[j]);
}
__global__ void silu_mul_kernel(const float* gy, const float* uy, size_t n, float* h) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float g = gy[i]; h[i] = (g / (1.0f + expf(-g))) * uy[i]; }
}

inline int cdiv(int a, int b) { return (a + b - 1) / b; }

// One matrix GEMV: x16 [tokens*k] fp16 -> y [tokens*n] f32, using ws scratch.
void gemv(const Exl3Mat& m, const uint16_t* x16, int tokens, float* y, Exl3Workspace& ws, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    const int k = m.in(), n = m.out();
    uint16_t* what = (uint16_t*)ws.what();
    float* xh = (float*)ws.xh();
    decode_kernel<<<m.ki * m.nj, 256, 0, st>>>(m.trellis, m.ki, m.nj, m.bits, m.frac, m.cb, what);
    prescale_kernel<<<cdiv(tokens * k, 128), 128, 0, st>>>(x16, m.suh, k, tokens, xh);
    had_kernel<<<tokens * (k / 128), 128, 0, st>>>(xh, k, tokens);
    gemv_kernel<<<cdiv(tokens * n, 128), 128, 0, st>>>(what, xh, k, n, tokens, y);
    had_kernel<<<tokens * (n / 128), 128, 0, st>>>(y, n, tokens);
    postscale_kernel<<<cdiv(tokens * n, 128), 128, 0, st>>>(y, m.svh, n, tokens);
}

}  // namespace

Exl3Workspace::Exl3Workspace() = default;
Exl3Workspace::~Exl3Workspace() {
    if (what_) cudaFree(what_); if (xh_) cudaFree(xh_); if (y_) cudaFree(y_);
    if (h_) cudaFree(h_); if (x16_) cudaFree(x16_); if (h16_) cudaFree(h16_);
    if (fxh_) cudaFree(fxh_); if (fz_) cudaFree(fz_); if (ffn_) cudaFree(ffn_);
}
static bool grow(void*& p, size_t& cap, size_t need) {
    if (cap >= need) return true;
    if (p) cudaFree(p);
    if (cudaMalloc(&p, need) != cudaSuccess) { p = nullptr; cap = 0; return false; }
    cap = need; return true;
}
bool Exl3Workspace::reserve(int k, int n, int H, int FF, int tokens) {
    const size_t tk = (size_t)tokens * k, tn = (size_t)tokens * n, tH = (size_t)tokens * H, tF = (size_t)tokens * FF;
    const size_t what_need = (size_t)k * n * 2;
    if (!grow(what_, what_cap_, what_need > (size_t)H * FF * 2 ? what_need : (size_t)H * FF * 2)) return false;
    if (!grow(xh_, xh_cap_, (tk > tH ? tk : tH) * 4)) return false;
    if (!grow(y_, y_cap_, (tn > tH ? tn : tH) * 4)) return false;
    if (!grow(h_, h_cap_, tF * 4)) return false;
    if (!grow(x16_, x16_cap_, (tk > tH ? tk : tH) * 2)) return false;
    if (!grow(h16_, h16_cap_, tF * 2)) return false;
    return true;
}

bool Exl3Workspace::reserve_fused(int max_in, int max_out, uint64_t ffn_bytes) {
    return grow(fxh_, fxh_cap_, (size_t)max_in * 4) && grow(fz_, fz_cap_, (size_t)max_out * 4) &&
           grow(ffn_, ffn_cap_, (size_t)ffn_bytes);
}

bool exl3_ref_gemv() {
    static const bool on = [] { const char* e = std::getenv("STRATA_EXL3_REF_GEMV"); return e && *e == '1'; }();
    return on;
}

void exl3_gemv_f32(const float* x, const Exl3Mat& m, float* y, Exl3Workspace& ws, void* stream) {
    if (!exl3_ref_gemv() && exl3_fused_supported(m) && ws.fxh_cap() >= (size_t)m.in() && ws.fz_cap() >= (size_t)m.out()) {
        exl3_gemv_fused_f32(x, m, y, ws.fxh(), ws.fz(), stream);
        return;
    }
    if (exl3_ref_gemv() == false) {
        std::fprintf(stderr, "exl3: fused GEMV cannot take a %dx%d K%d cb%d matrix (workspace %zu/%zu)\n",
                     m.in(), m.out(), m.bits, m.cb, ws.fxh_cap(), ws.fz_cap());
        std::abort();   // fail closed: the reference path's workspace is not reserved in fused mode
    }
    cudaStream_t st = (cudaStream_t)stream;
    const int k = m.in();
    uint16_t* x16 = (uint16_t*)ws.x16();
    f32_to_f16_kernel<<<cdiv(k, 128), 128, 0, st>>>(x, x16, (size_t)k);
    gemv(m, x16, 1, y, ws, stream);
}

void exl3_expert_ffn_gpu(const Exl3Group& g, const float* x, int tokens, float* out,
                         Exl3Workspace& ws, void* stream) {
    if (!exl3_ref_gemv()) {
        core::Exl3ExpertDesc d;
        d.gate.ki = g.gate.ki; d.gate.nj = g.gate.nj; d.up.ki = g.up.ki; d.up.nj = g.up.nj;
        d.down.ki = g.down.ki; d.down.nj = g.down.nj;
        if (ws.ffn_cap() < exl3_moe_scratch_bytes(d, tokens) || !exl3_ffn_mats_fused(g, x, tokens, out, ws.ffn(), stream)) {
            std::fprintf(stderr, "exl3: fused expert FFN refused (%d tokens, scratch %zu)\n", tokens, ws.ffn_cap());
            std::abort();
        }
        return;
    }
    cudaStream_t st = (cudaStream_t)stream;
    const int H = g.gate.in(), FF = g.gate.out();
    uint16_t* x16 = (uint16_t*)ws.x16();
    uint16_t* h16 = (uint16_t*)ws.h16();
    float* h = (float*)ws.h();
    float* gy = (float*)ws.y();      // gate output [tokens*FF] (y buffer sized >= tokens*H >= tokens*FF? FF<H yes)
    // gate and up outputs need two [tokens*FF] buffers; use h for one and a second region.  ws.h is
    // tokens*FF; reuse ws.xh tail is unsafe.  Allocate uy in the y buffer's second half when H>=2*FF
    // (H=2560, FF=640 -> H>=2*FF).  gy = y[0..tF), uy = y[tF..2tF).
    float* uy = gy + (size_t)tokens * FF;
    f32_to_f16_kernel<<<cdiv(tokens * H, 128), 128, 0, st>>>(x, x16, (size_t)tokens * H);
    gemv(g.gate, x16, tokens, gy, ws, stream);
    gemv(g.up, x16, tokens, uy, ws, stream);
    silu_mul_kernel<<<cdiv(tokens * FF, 128), 128, 0, st>>>(gy, uy, (size_t)tokens * FF, h);
    f32_to_f16_kernel<<<cdiv(tokens * FF, 128), 128, 0, st>>>(h, h16, (size_t)tokens * FF);
    gemv(g.down, h16, tokens, out, ws, stream);
}

void exl3_reconstruct_weight(const Exl3Mat& m, uint16_t* out, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    decode_kernel<<<m.ki * m.nj, 256, 0, st>>>(m.trellis, m.ki, m.nj, m.bits, m.frac, m.cb, out);
    // W_hat is the rotated basis; the full original-basis reconstruct (Hadamard + scales) is done by
    // the caller via gemv when needed.  Here out is W_hat (matches the CPU exl3_decode_weight_hat).
}

// Global per-device workspace registry for the dense dispatch.  Reserved before graph capture.
namespace {
__global__ void embed_bf16_kernel(const uint16_t* row, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { uint32_t f = (uint32_t)row[i] << 16; float v; memcpy(&v, &f, 4); out[i] = v; }
}
}
void exl3_embed_bf16_row(const uint16_t* row, float* out, int n, void* stream) {
    embed_bf16_kernel<<<cdiv(n, 128), 128, 0, (cudaStream_t)stream>>>(row, out, n);
}

namespace {
std::mutex g_exl3_ws_mu;
std::map<int, std::unique_ptr<Exl3Workspace>> g_exl3_ws;
}
Exl3Workspace& exl3_workspace(int device) {
    std::lock_guard<std::mutex> lk(g_exl3_ws_mu);
    auto it = g_exl3_ws.find(device);
    if (it == g_exl3_ws.end()) it = g_exl3_ws.emplace(device, std::make_unique<Exl3Workspace>()).first;
    return *it->second;
}
bool exl3_reserve(int device, int k, int n, int H, int FF, int tokens) {
    Exl3Workspace& ws = exl3_workspace(device);
    // the materializing reference path needs W_hat of the largest matrix (k*n fp16): only in its A/B arm
    if (exl3_ref_gemv() && !ws.reserve(k, n, H, FF, tokens)) return false;
    core::Exl3ExpertDesc d;
    d.gate.ki = H / 16; d.gate.nj = FF / 16; d.up = d.gate; d.down.ki = FF / 16; d.down.nj = H / 16;
    return ws.reserve_fused(k > H ? k : H, n > H ? n : H, exl3_moe_scratch_bytes(d, tokens));
}

}  // namespace strata::kernels