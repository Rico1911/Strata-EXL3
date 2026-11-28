// tests/exl3_engine_gpu_parity.cu - verifies the ENGINE EXL3 GPU module (src/kernels/cuda/exl3.cu:
// Exl3Workspace + exl3_gemv_f32 + exl3_expert_ffn_gpu) against the CPU codec on real experts/dense.
// This is the module the generate.cpp dispatch will call.  gfx1201.  EXL3-PORT-GUIDE.md P2/P3.
#include "strata/kernels/exl3.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include "strata/kernels/cpu/exl3_expert.hpp"
#include "strata/artifact/exl3_model.hpp"
#include "strata/core/exl3_format.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;
using namespace strata::kernels::cpu;
using strata::Exl3Model;
using strata::Exl3Linear;

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    std::printf("HIP error %s at %d\n", hipGetErrorString(e), __LINE__); std::exit(1); } } while (0)

namespace {
float h2f(uint16_t h) { uint32_t f = (uint32_t)h << 16; /*bf16 not used*/ float o; std::memcpy(&o, &f, 4); return o; }
// proper fp16->f32
float hf(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1F, man = h & 0x3FF, f;
    if (exp == 0) { if (!man) f = sign; else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; --exp; } man &= 0x3FF; f = sign | (exp << 23) | (man << 13); } }
    else if (exp == 0x1F) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float o; std::memcpy(&o, &f, 4); return o;
}
uint16_t fh(float x) {
    uint32_t u; std::memcpy(&u, &x, 4); uint32_t sign = (u >> 16) & 0x8000u, absu = u & 0x7FFFFFFFu;
    if (absu >= 0x7F800000u) return (uint16_t)(sign | (absu > 0x7F800000u ? 0x7E00u : 0x7C00u));
    int e = (int)((u >> 23) & 0xFF) - 127 + 15; uint32_t m = u & 0x7FFFFFu;
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) { if (e < -10) return (uint16_t)sign; m |= 0x800000u; uint32_t s = 14 - (uint32_t)e, hh = m >> s, rem = m & ((1u << s) - 1), half = 1u << (s - 1); if (rem > half || (rem == half && (hh & 1))) ++hh; return (uint16_t)(sign | hh); }
    uint32_t hh = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1FFFu; if (rem > 0x1000u || (rem == 0x1000u && (hh & 1))) ++hh; return (uint16_t)(sign | hh);
}
uint16_t* up(const uint16_t* src, size_t n) { uint16_t* d; CK(hipMalloc(&d, n * 2)); CK(hipMemcpy(d, src, n * 2, hipMemcpyHostToDevice)); return d; }
Exl3Mat mat(const Exl3Linear& L) {
    Exl3Mat m; m.trellis = up(L.trellis, (size_t)L.ki * L.nj * L.words());
    m.suh = up(L.suh, (size_t)L.in()); m.svh = up(L.svh, (size_t)L.out());
    m.ki = L.ki; m.nj = L.nj; m.bits = L.bits; m.frac = L.frac; m.cb = L.cb; return m;
}
void freemat(Exl3Mat& m) { hipFree((void*)m.trellis); hipFree((void*)m.suh); hipFree((void*)m.svh); }
double rel(const float* a, const float* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) { double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: exl3_engine_gpu_parity <model-dir> [device]\n"); return 2; }
    CK(hipSetDevice(argc > 2 ? std::atoi(argv[2]) : 0));
    Exl3Model model(argv[1]);
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int H = 2560, FF = 640;
    int fail = 0, nffn = 0, ndense = 0; double worstF = 0, worstD = 0;

    // FFN: GPU engine module vs CPU exl3_expert_ffn
    const int layers[] = {0, 1, 11, 23, 35, 47};
    const int experts[] = {0, 7, 255, 511};
    strata::core::Exl3ExpertDesc desc;
    strata::core::exl3_expert_layout(H, FF, 4, 0, strata::core::kExl3CbMul1, desc);
    for (int l : layers) for (int e : experts) {
        const std::string pre = "model.language_model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + ".";
        Exl3Linear Lg = model.linear(pre + "gate_proj"), Lu = model.linear(pre + "up_proj"), Ld = model.linear(pre + "down_proj");
        Exl3Group g; g.gate = mat(Lg); g.up = mat(Lu); g.down = mat(Ld);
        // CPU reference blob
        std::vector<uint8_t> blob(desc.blob_bytes);
        const strata::core::Exl3RoleDesc* rd[3] = {&desc.gate, &desc.up, &desc.down};
        const Exl3Linear* Ls[3] = {&Lg, &Lu, &Ld};
        for (int r = 0; r < 3; ++r) {
            std::memcpy(blob.data() + rd[r]->trellis_off, Ls[r]->trellis, rd[r]->trellis_bytes());
            std::memcpy(blob.data() + rd[r]->suh_off, Ls[r]->suh, rd[r]->suh_bytes());
            std::memcpy(blob.data() + rd[r]->svh_off, Ls[r]->svh, rd[r]->svh_bytes());
        }
        Exl3Workspace ws;
        if (!ws.reserve(H, H, H, FF, 4)) { std::printf("FAIL reserve\n"); return 1; }
        for (int nt : {1, 2, 4}) {
            std::vector<float> x((size_t)nt * H), ycpu((size_t)nt * H), ygpu((size_t)nt * H);
            for (auto& v : x) v = dist(rng);
            exl3_expert_ffn(desc, blob.data(), x.data(), nt, ycpu.data());
            float* d_x; float* d_y;
            CK(hipMalloc(&d_x, (size_t)nt * H * 4)); CK(hipMalloc(&d_y, (size_t)nt * H * 4));
            CK(hipMemcpy(d_x, x.data(), (size_t)nt * H * 4, hipMemcpyHostToDevice));
            exl3_expert_ffn_gpu(g, d_x, nt, d_y, ws, nullptr);
            CK(hipDeviceSynchronize());
            CK(hipMemcpy(ygpu.data(), d_y, (size_t)nt * H * 4, hipMemcpyDeviceToHost));
            double er = rel(ygpu.data(), ycpu.data(), ygpu.size());
            if (er > worstF) worstF = er;
            if (er > 3e-3) { std::printf("FAIL FFN L%d E%d nt%d rel=%.3e\n", l, e, nt, er); fail = 1; }
            ++nffn;
            hipFree(d_x); hipFree(d_y);
        }
        freemat(g.gate); freemat(g.up); freemat(g.down);
    }

    // Dense GEMV: GPU exl3_gemv_f32 vs CPU exl3_folded_gemv (gate_proj as a dense matrix)
    for (int l : layers) {
        const std::string base = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.0.gate_proj";
        Exl3Linear L = model.linear(base);
        Exl3Mat m = mat(L);
        const int k = L.in(), n = L.out();
        std::vector<float> x(k), ycpu(n), ygpu(n);
        for (auto& v : x) v = dist(rng);
        std::vector<uint16_t> x16(k); for (int i = 0; i < k; ++i) x16[i] = fh(x[i]);
        exl3_folded_gemv(L.trellis, L.ki, L.nj, L.bits, (Exl3Codebook)L.cb, L.suh, L.svh, x16.data(), 1, ycpu.data(), L.frac);
        Exl3Workspace ws; ws.reserve(k, n, k, n, 1);
        float *d_x, *d_y; CK(hipMalloc(&d_x, k * 4)); CK(hipMalloc(&d_y, n * 4));
        CK(hipMemcpy(d_x, x.data(), k * 4, hipMemcpyHostToDevice));
        exl3_gemv_f32(d_x, m, d_y, ws, nullptr);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(ygpu.data(), d_y, n * 4, hipMemcpyDeviceToHost));
        double er = rel(ygpu.data(), ycpu.data(), n);
        if (er > worstD) worstD = er;
        if (er > 2e-3) { std::printf("FAIL dense L%d rel=%.3e\n", l, er); fail = 1; }
        ++ndense;
        hipFree(d_x); hipFree(d_y); freemat(m);
    }
    std::printf("engine GPU module: FFN=%d (worst rel %.3e), dense=%d (worst rel %.3e)\n", nffn, worstF, ndense, worstD);
    std::printf("EXL3 engine GPU module parity: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}