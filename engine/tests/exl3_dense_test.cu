// tests/exl3_dense_test.cu - P3 task 1: the EXL3 dense loader builds a valid engine WeightTable
// (check_all passes), EXL3 linears carry a device Exl3Mat, and the GPU GEMV on a GDN (Vr::OutV) and a
// QSA projection matches the CPU folded codec on the uploaded (permuted) trellis.  The Vr/Vt role
// mapping is the verified Strata-EXL3-fork table (roles.py 1078/1078).  gfx1201.
#include "strata/core/exl3_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/exl3.hpp"
#include "strata/kernels/cpu/exl3.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::printf("HIP err %s @%d\n", hipGetErrorString(e), __LINE__); std::exit(1);} } while (0)

namespace {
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
    if (e <= 0) { if (e < -10) return (uint16_t)sign; m |= 0x800000u; uint32_t s = 14 - (uint32_t)e, h = m >> s, rem = m & ((1u << s) - 1), half = 1u << (s - 1); if (rem > half || (rem == half && (h & 1))) ++h; return (uint16_t)(sign | h); }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1FFFu; if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h; return (uint16_t)(sign | h);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: exl3_dense_test <model-dir> [device]\n"); return 2; }
    CK(hipSetDevice(argc > 2 ? std::atoi(argv[2]) : 0));
    ModelGeometry g;   // flash_next defaults: 2560/48/512/10/640
    WeightTable wt;
    Exl3Dense dense;
    std::string err;
    if (!dense.build(argv[1], wt, g, err)) { std::printf("FAIL build: %s\n", err.c_str()); return 1; }
    std::printf("dense built: %zu tensors, exl3 %.2f GiB, arena %.2f GiB\n", wt.all().size(),
                dense.exl3_bytes() / 1073741824.0, dense.arena_bytes() / 1073741824.0);

    int fail = 0;
    auto need = [&](const char* name, bool exl3) {
        const WeightRef* w = wt.find(name);
        if (!w) { std::printf("FAIL missing %s\n", name); fail = 1; return; }
        if (exl3 && !w->exl3) { std::printf("FAIL %s: no exl3 descriptor\n", name); fail = 1; }
        if (!exl3 && !w->data) { std::printf("FAIL %s: no data\n", name); fail = 1; }
    };
    need("token_embd.weight", false);
    need("output.weight", true);
    need("blk.0.attn_qkv.weight", true);   // GDN Vr::OutV
    need("blk.0.ssm_out.weight", true);    // GDN Vr::In
    need("blk.3.attn_q.weight", true);     // QSA
    need("blk.0.ffn_gate_inp.weight", false);  // router
    need("blk.0.ffn_gate_shexp.weight", true); // shared expert
    need("blk.1.ple_key.weight", false);

    // GPU GEMV vs CPU folded codec on the uploaded (permuted) trellis of a GDN and a QSA projection.
    std::mt19937 rng(555);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto gemv_check = [&](const char* name) {
        const WeightRef* w = wt.find(name);
        if (!w || !w->exl3) return;
        const Exl3Mat* m = (const Exl3Mat*)w->exl3;
        const int k = m->in(), n = m->out();
        // read the device trellis/suh/svh back to host for the CPU reference
        std::vector<uint16_t> tr((size_t)m->ki * m->nj * m->words()), su(k), sv(n);
        CK(hipMemcpy(tr.data(), m->trellis, tr.size() * 2, hipMemcpyDeviceToHost));
        CK(hipMemcpy(su.data(), m->suh, k * 2, hipMemcpyDeviceToHost));
        CK(hipMemcpy(sv.data(), m->svh, n * 2, hipMemcpyDeviceToHost));
        std::vector<float> x(k), ycpu(n), ygpu(n);
        for (auto& v : x) v = dist(rng);
        std::vector<uint16_t> x16(k); for (int i = 0; i < k; ++i) x16[i] = fh(x[i]);
        cpu::exl3_folded_gemv(tr.data(), m->ki, m->nj, m->bits, (cpu::Exl3Codebook)m->cb,
                              su.data(), sv.data(), x16.data(), 1, ycpu.data(), m->frac);
        Exl3Workspace ws; ws.reserve(k, n, k, n, 1);
        float *d_x, *d_y; CK(hipMalloc(&d_x, k * 4)); CK(hipMalloc(&d_y, n * 4));
        CK(hipMemcpy(d_x, x.data(), k * 4, hipMemcpyHostToDevice));
        exl3_gemv_f32(d_x, *m, d_y, ws, nullptr);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(ygpu.data(), d_y, n * 4, hipMemcpyDeviceToHost));
        double num = 0, den = 0;
        for (int j = 0; j < n; ++j) { double d = (double)ygpu[j] - ycpu[j]; num += d * d; den += (double)ycpu[j] * ycpu[j]; }
        double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        bool finite = true; for (int j = 0; j < n; ++j) if (!std::isfinite(ygpu[j])) finite = false;
        std::printf("  GEMV %-26s k=%5d n=%6d rel=%.3e %s\n", name, k, n, rel, finite ? "" : "NONFINITE!");
        if (rel > 2e-3 || !finite) fail = 1;
        hipFree(d_x); hipFree(d_y);
    };
    gemv_check("blk.0.attn_qkv.weight");
    gemv_check("blk.0.ssm_out.weight");
    gemv_check("blk.3.attn_q.weight");
    gemv_check("blk.0.ffn_gate_shexp.weight");
    gemv_check("output.weight");

    std::printf("EXL3 dense loader integration: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}