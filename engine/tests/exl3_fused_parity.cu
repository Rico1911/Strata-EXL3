// tests/exl3_fused_parity.cu - the fused EXL3 decode-GEMV (src/kernels/cuda/exl3_fused.cu) against the
// verified CPU codec on REAL model tensors, plus kernel timings.  gfx1201.  EXL3-PORT-GUIDE.md P2.
//   dense:  exl3_gemv_fused_f32 vs exl3_folded_gemv (x rounded to fp16 first, the engine contract)
//   routed: exl3_moe_rows_slots (blobs in a strided "cache", slot table, one skipped route) vs
//           exl3_expert_ffn (CPU pool path) - unweighted rows
//   shared: exl3_ffn_mats_fused vs exl3_expert_ffn
#include "strata/kernels/exl3.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include "strata/kernels/cpu/exl3_expert.hpp"
#include "strata/artifact/exl3_model.hpp"
#include "strata/artifact/exl3_blob_source.hpp"
#include "strata/core/exl3_format.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels;
using namespace strata::kernels::cpu;
using strata::Exl3Linear;
using strata::Exl3Model;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("HIP error %s at %d\n", hipGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

namespace {
uint16_t* up(const void* src, size_t bytes) { uint16_t* d; CK(hipMalloc(&d, bytes)); CK(hipMemcpy(d, src, bytes, hipMemcpyHostToDevice)); return d; }
Exl3Mat mat(const Exl3Linear& L) {
    Exl3Mat m; m.trellis = up(L.trellis, (size_t) L.ki * L.nj * L.words() * 2);
    m.suh = up(L.suh, (size_t) L.in() * 2); m.svh = up(L.svh, (size_t) L.out() * 2);
    m.ki = L.ki; m.nj = L.nj; m.bits = L.bits; m.frac = L.frac; m.cb = L.cb; return m;
}
void freemat(Exl3Mat& m) { (void) hipFree((void*) m.trellis); (void) hipFree((void*) m.suh); (void) hipFree((void*) m.svh); }
double rel(const float* a, const float* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) { double d = (double) a[i] - b[i]; num += d * d; den += (double) b[i] * b[i]; }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}
template <typename F> float time_ms(F&& f, int reps) {
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    for (int w = 0; w < 30; ++w) f(); CK(hipDeviceSynchronize());
    CK(hipEventRecord(a)); for (int i = 0; i < reps * 5; ++i) f(); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
    float ms = 0; CK(hipEventElapsedTime(&ms, a, b)); (void) hipEventDestroy(a); (void) hipEventDestroy(b);
    return ms / (reps * 5);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: exl3_fused_parity <model-dir> [device]\n"); return 2; }
    CK(hipSetDevice(argc > 2 ? std::atoi(argv[2]) : 0));
    const std::string dir = argv[1];
    Exl3Model model(dir);
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int fail = 0;
    const std::string P = "model.language_model.layers.";

    // ---------------- codebooks: the fused kernels' decode of every 16-bit window, bit for bit ----------------
    {
        uint32_t* d_cb; CK(hipMalloc(&d_cb, 65536 * 4));
        std::vector<uint32_t> gpu(65536);
        std::vector<uint16_t> lut(65536);
        for (int cb = 0; cb < 3; ++cb) {
            exl3_fused_codebook(cb, d_cb, nullptr);
            CK(hipDeviceSynchronize());
            CK(hipMemcpy(gpu.data(), d_cb, 65536 * 4, hipMemcpyDeviceToHost));
            exl3_codebook_lut((Exl3Codebook) cb, lut.data());
            int bad = 0;
            for (int w = 0; w < 65536; ++w) bad += (uint16_t) gpu[w] != lut[w];
            std::printf("codebook %d (0=3inst 1=mcg 2=mul1): %d/65536 mismatches\n", cb, bad);
            if (bad) fail = 1;
        }
        (void) hipFree(d_cb);
    }

    // ---------------- dense ----------------
    const std::string dense[] = {
        P + "0.linear_attn.in_proj_qkv", P + "0.linear_attn.in_proj_z", P + "0.linear_attn.out_proj",
        P + "3.self_attn.q_proj", P + "3.self_attn.k_proj", P + "3.self_attn.o_proj",
        P + "5.mlp.shared_expert.gate_proj", P + "5.mlp.shared_expert.down_proj", "lm_head",
    };
    double worst_dense = 0;
    for (const std::string& name : dense) {
        if (!model.has(name)) { std::printf("skip %s (absent)\n", name.c_str()); continue; }
        Exl3Linear L = model.linear(name);
        Exl3Mat m = mat(L);
        if (!exl3_fused_supported(m)) { std::printf("FAIL %s: fused path refuses K%d cb%d frac%d\n", name.c_str(), L.bits, L.cb, L.frac); fail = 1; freemat(m); continue; }
        const int k = L.in(), n = L.out();
        std::vector<float> x(k), ycpu(n), ygpu(n);
        for (auto& v : x) v = dist(rng);
        std::vector<uint16_t> x16(k); for (int i = 0; i < k; ++i) x16[i] = exl3_f2h(x[i]);
        exl3_folded_gemv(L.trellis, L.ki, L.nj, L.bits, (Exl3Codebook) L.cb, L.suh, L.svh, x16.data(), 1, ycpu.data(), L.frac);
        float *d_x, *d_y, *d_xh, *d_z;
        CK(hipMalloc(&d_x, k * 4)); CK(hipMalloc(&d_y, n * 4)); CK(hipMalloc(&d_xh, k * 4)); CK(hipMalloc(&d_z, n * 4));
        CK(hipMemcpy(d_x, x.data(), k * 4, hipMemcpyHostToDevice));
        exl3_gemv_fused_f32(d_x, m, d_y, d_xh, d_z, nullptr);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(ygpu.data(), d_y, n * 4, hipMemcpyDeviceToHost));
        const double er = rel(ygpu.data(), ycpu.data(), n);
        worst_dense = std::max(worst_dense, er);
        const float ms = time_ms([&] { exl3_gemv_fused_f32(d_x, m, d_y, d_xh, d_z, nullptr); }, 20);
        const double bytes = (double) L.ki * L.nj * L.words() * 2;
        std::printf("dense %-58s %5dx%-6d K%d cb%d rel=%.2e  %.3f ms  %.0f GB/s\n", name.c_str(), k, n, L.bits, L.cb, er, ms, bytes / ms / 1e6);
        if (er > 1e-4) { std::printf("FAIL dense %s rel=%.3e\n", name.c_str(), er); fail = 1; }
        {   // the decode window's shape: 4 rows, warmed, then 1 row again for the same clocks
            float *d_x4, *d_y4, *d_xh4, *d_z4;
            CK(hipMalloc(&d_x4, (size_t) 4 * k * 4)); CK(hipMalloc(&d_y4, (size_t) 4 * n * 4));
            CK(hipMalloc(&d_xh4, (size_t) 4 * k * 4)); CK(hipMalloc(&d_z4, (size_t) 4 * n * 4));
            {
                std::vector<float> hx((size_t) 4 * k);
                for (auto& v : hx) v = dist(rng) * 0.5f;
                CK(hipMemcpy(d_x4, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
                exl3_gemv_fused_rows_f32(d_x4, k, 4, m, d_y4, n, d_xh4, d_z4, nullptr);   // 4 rows (small-M WMMA)
                CK(hipDeviceSynchronize());
                std::vector<float> y4((size_t) 4 * n), y1(n);
                CK(hipMemcpy(y4.data(), d_y4, y4.size() * 4, hipMemcpyDeviceToHost));
                double w4 = 0;
                for (int r = 0; r < 4; ++r) {
                    exl3_gemv_fused_rows_f32(d_x4 + (size_t) r * k, k, 1, m, d_y, n, d_xh, d_z, nullptr);   // 1 row (f32 GEMV)
                    CK(hipDeviceSynchronize());
                    CK(hipMemcpy(y1.data(), d_y, n * 4, hipMemcpyDeviceToHost));
                    w4 = std::max(w4, rel(y4.data() + (size_t) r * n, y1.data(), n));
                }
                std::printf("           %-50s 4 rows vs 1-row GEMV worst rel %.2e\n", "", w4);
                if (w4 > 1e-5) { std::printf("FAIL multi-row %s rel=%.3e\n", name.c_str(), w4); fail = 1; }
            }
            for (int w = 0; w < 50; ++w) exl3_gemv_fused_rows_f32(d_x4, k, 4, m, d_y4, n, d_xh4, d_z4, nullptr);
            const float ms4 = time_ms([&] { exl3_gemv_fused_rows_f32(d_x4, k, 4, m, d_y4, n, d_xh4, d_z4, nullptr); }, 50);
            const float ms1 = time_ms([&] { exl3_gemv_fused_rows_f32(d_x4, k, 1, m, d_y4, n, d_xh4, d_z4, nullptr); }, 50);
            const double bytes4 = (double) L.ki * L.nj * L.words() * 2;
            const float ms2 = time_ms([&] { exl3_gemv_fused_rows_f32(d_x4, k, 2, m, d_y4, n, d_xh4, d_z4, nullptr); }, 50);
            const float ms3 = time_ms([&] { exl3_gemv_fused_rows_f32(d_x4, k, 3, m, d_y4, n, d_xh4, d_z4, nullptr); }, 50);
            std::printf("dense warm %-50s 1 row %.4f ms (%.0f GB/s)  2 rows %.4f  3 rows %.4f  4 rows %.4f ms (%.0f GB/s)\n", name.c_str(), ms1,
                        bytes4 / ms1 / 1e6, ms2, ms3, ms4, bytes4 / ms4 / 1e6);
            if (exl3_dense_wmma_supported(m)) {
                uint16_t* d_xr4; CK(hipMalloc(&d_xr4, (size_t) 16 * k * 2));
                for (int w = 0; w < 50; ++w) exl3_dense_wmma_f32(d_x4, k, 4, m, d_y4, n, d_xr4, nullptr);
                const float msw = time_ms([&] { exl3_dense_wmma_f32(d_x4, k, 4, m, d_y4, n, d_xr4, nullptr); }, 50);
                std::printf("           %-50s 4 rows dense WMMA %.4f ms (%.0f GB/s)\n", "", msw, bytes4 / msw / 1e6);
                (void) hipFree(d_xr4);
            }
            (void) hipFree(d_x4); (void) hipFree(d_y4); (void) hipFree(d_xh4); (void) hipFree(d_z4);
        }
        (void) hipFree(d_x); (void) hipFree(d_y); (void) hipFree(d_xh); (void) hipFree(d_z); freemat(m);
    }

    // ---------------- routed experts via slot table ----------------
    strata::Exl3BlobReader rd(dir);
    if (!rd.ok()) { std::printf("FAIL blob reader\n"); return 1; }
    const strata::core::Exl3ExpertDesc desc = rd.desc();
    const int H = desc.gate.in(), FF = desc.gate.out();
    const uint64_t stride = (desc.blob_bytes + 255) & ~255ull;
    const int n_slots = 16, routes = 10;
    std::vector<uint8_t> host_cache((size_t) n_slots * stride, 0);
    const int layer = 23;
    const int experts[n_slots] = {3, 17, 44, 101, 128, 200, 255, 256, 300, 333, 400, 421, 480, 500, 510, 511};
    for (int s = 0; s < n_slots; ++s)
        if (!rd.copy_blob(layer, experts[s], host_cache.data() + (size_t) s * stride)) { std::printf("FAIL copy_blob\n"); return 1; }
    uint8_t* d_cache; CK(hipMalloc(&d_cache, host_cache.size()));
    CK(hipMemcpy(d_cache, host_cache.data(), host_cache.size(), hipMemcpyHostToDevice));
    const int32_t slots[routes] = {5, 0, 15, 7, 9, 2, -1, 11, 3, 13};   // route 6 skipped
    const int32_t dsts[routes] = {9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
    int32_t *d_slot, *d_dst; CK(hipMalloc(&d_slot, sizeof slots)); CK(hipMalloc(&d_dst, sizeof dsts));
    CK(hipMemcpy(d_slot, slots, sizeof slots, hipMemcpyHostToDevice)); CK(hipMemcpy(d_dst, dsts, sizeof dsts, hipMemcpyHostToDevice));
    std::vector<float> x(H); for (auto& v : x) v = dist(rng) * 0.5f;
    float *d_x, *d_out; CK(hipMalloc(&d_x, H * 4)); CK(hipMalloc(&d_out, (size_t) routes * H * 4));
    CK(hipMemcpy(d_x, x.data(), H * 4, hipMemcpyHostToDevice));
    CK(hipMemset(d_out, 0, (size_t) routes * H * 4));
    void* scratch; CK(hipMalloc(&scratch, exl3_moe_scratch_bytes(desc, routes)));
    if (!exl3_moe_rows_slots(d_cache, stride, d_slot, routes, nullptr, desc, d_x, 0, nullptr, d_dst, d_out, H, scratch, nullptr)) {
        std::printf("FAIL exl3_moe_rows_slots refused the descriptor\n"); return 1;
    }
    CK(hipDeviceSynchronize());
    std::vector<float> gpu((size_t) routes * H);
    CK(hipMemcpy(gpu.data(), d_out, gpu.size() * 4, hipMemcpyDeviceToHost));
    double worst_routed = 0;
    for (int r = 0; r < routes; ++r) {
        const float* g = gpu.data() + (size_t) dsts[r] * H;
        if (slots[r] < 0) {
            double mx = 0; for (int i = 0; i < H; ++i) mx = std::max(mx, (double) std::fabs(g[i]));
            if (mx != 0) { std::printf("FAIL skipped route wrote its row\n"); fail = 1; }
            continue;
        }
        std::vector<float> cpu(H);
        exl3_expert_ffn(desc, host_cache.data() + (size_t) slots[r] * stride, x.data(), 1, cpu.data());
        const double er = rel(g, cpu.data(), H);
        worst_routed = std::max(worst_routed, er);
        if (er > 1e-4) { std::printf("FAIL routed L%d E%d rel=%.3e\n", layer, experts[slots[r]], er); fail = 1; }
    }
    const float ms_routed = time_ms([&] {
        exl3_moe_rows_slots(d_cache, stride, d_slot, routes, nullptr, desc, d_x, 0, nullptr, d_dst, d_out, H, scratch, nullptr); }, 20);
    std::printf("routed: 9 live routes of L%d, worst rel %.2e, %.3f ms per layer (%.0f GB/s of blob)\n", layer, worst_routed,
                ms_routed, 9.0 * desc.blob_bytes / ms_routed / 1e6);

    // ---------------- grouped verify plan: 3 groups (3, 1, 2 entries) over 3 token rows ----------------
    {
        const int T3 = 3, ng = 3, ne = 6;
        std::vector<float> x3((size_t) T3 * H); for (auto& v : x3) v = dist(rng) * 0.5f;
        const int gslot[ng] = {4, 9, 12};
        std::vector<unsigned long long> gp(ng);
        for (int g = 0; g < ng; ++g) gp[g] = (unsigned long long) (d_cache + (size_t) gslot[g] * stride);
        const int32_t gs[ng + 1] = {0, 3, 4, 6}, ngv = ng;
        const int32_t tok[ne] = {0, 1, 2, 1, 0, 2}, dst[ne] = {5, 1, 3, 0, 4, 2};
        unsigned long long* d_gp; int32_t *d_gs, *d_ng, *d_tok, *d_dst; float *d_x3, *d_o3; void* sc3;
        CK(hipMalloc(&d_gp, sizeof(unsigned long long) * ng)); CK(hipMalloc(&d_gs, sizeof gs)); CK(hipMalloc(&d_ng, 4));
        CK(hipMalloc(&d_tok, sizeof tok)); CK(hipMalloc(&d_dst, sizeof dst));
        CK(hipMalloc(&d_x3, x3.size() * 4)); CK(hipMalloc(&d_o3, (size_t) ne * H * 4));
        CK(hipMalloc(&sc3, exl3_moe_grouped_scratch_bytes(desc, ne)));
        CK(hipMemcpy(d_gp, gp.data(), sizeof(unsigned long long) * ng, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_gs, gs, sizeof gs, hipMemcpyHostToDevice)); CK(hipMemcpy(d_ng, &ngv, 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_tok, tok, sizeof tok, hipMemcpyHostToDevice)); CK(hipMemcpy(d_dst, dst, sizeof dst, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_x3, x3.data(), x3.size() * 4, hipMemcpyHostToDevice));
        double worst_g = 0;
        for (int mr : {0, 3}) {   // per entry, then grouped
            CK(hipMemset(d_o3, 0, (size_t) ne * H * 4));
            if (!exl3_moe_grouped(d_gp, d_gs, d_ng, d_dst, d_tok, ne, desc, d_x3, H, d_o3, H, sc3, nullptr, mr)) {
                std::printf("FAIL grouped refused\n"); fail = 1; break;
            }
            CK(hipDeviceSynchronize());
            std::vector<float> o3((size_t) ne * H);
            CK(hipMemcpy(o3.data(), d_o3, o3.size() * 4, hipMemcpyDeviceToHost));
            for (int g = 0; g < ng; ++g)
                for (int e = gs[g]; e < gs[g + 1]; ++e) {
                    std::vector<float> cpu(H);
                    exl3_expert_ffn(desc, host_cache.data() + (size_t) gslot[g] * stride, x3.data() + (size_t) tok[e] * H, 1, cpu.data());
                    const double er = rel(o3.data() + (size_t) dst[e] * H, cpu.data(), H);
                    worst_g = std::max(worst_g, er);
                    if (er > 1e-4) { std::printf("FAIL grouped(max_rows %d) g%d e%d rel=%.3e\n", mr, g, e, er); fail = 1; }
                }
        }
        std::printf("grouped plan (3 groups / 6 entries, per-entry and per-group GEMV): worst rel %.2e\n", worst_g);
    }

    // ---------------- decode-window shape (P6): one 4-slot group's layer - 40 entries over 4 tokens, ~37 distinct
    // experts drawn from 448 blobs (1.1 GB, past the 64 MB last-level cache), 16 plans cycled; GB/s of distinct blobs
    {
        const int NB = 448, T4 = 4, NP = 16;
        const uint64_t bstride = (desc.blob_bytes + 255) & ~255ull;
        uint8_t* d_big; CK(hipMalloc(&d_big, (size_t) NB * bstride));
        std::vector<uint8_t> tmp(desc.blob_bytes);
        for (int s = 0; s < NB; ++s) {
            if (!rd.copy_blob(s % 48, (s * 7) % 512, tmp.data())) { std::printf("FAIL copy_blob big\n"); return 1; }
            CK(hipMemcpy(d_big + (size_t) s * bstride, tmp.data(), desc.blob_bytes, hipMemcpyHostToDevice));
        }
        std::mt19937 r2(11);
        struct Plan { std::vector<unsigned long long> gp; std::vector<int32_t> gs, tok, dst; int ng; };
        std::vector<Plan> plans(NP);
        int max_e = 0, max_g = 0;
        double distinct = 0;
        for (auto& p : plans) {
            std::vector<int> ex(T4 * 10);
            for (auto& e : ex) e = (int) (r2() % NB);
            std::vector<std::pair<int, int>> ent;   // (blob, token)
            for (int t = 0; t < T4; ++t) for (int k = 0; k < 10; ++k) ent.push_back({ex[t * 10 + k], t});
            std::sort(ent.begin(), ent.end());
            p.gs.push_back(0);
            for (size_t i = 0; i < ent.size(); ++i) {
                if (i == 0 || ent[i].first != ent[i - 1].first) {
                    if (i) p.gs.push_back((int) i);
                    p.gp.push_back((unsigned long long) (d_big + (size_t) ent[i].first * bstride));
                }
                p.tok.push_back(ent[i].second);
                p.dst.push_back((int) i);
            }
            p.gs.push_back((int) ent.size());
            p.ng = (int) p.gp.size();
            distinct += p.ng;
            max_e = std::max(max_e, (int) ent.size()); max_g = std::max(max_g, p.ng);
        }
        distinct /= NP;
        unsigned long long* d_gp; int32_t *d_gs, *d_ng, *d_tok, *d_dst; float *d_x4w, *d_o4w; void* sc4;
        CK(hipMalloc(&d_gp, sizeof(unsigned long long) * max_g * NP)); CK(hipMalloc(&d_gs, 4 * (max_g + 1) * NP));
        CK(hipMalloc(&d_ng, 4 * NP)); CK(hipMalloc(&d_tok, 4 * max_e * NP)); CK(hipMalloc(&d_dst, 4 * max_e * NP));
        CK(hipMalloc(&d_x4w, (size_t) T4 * H * 4)); CK(hipMalloc(&d_o4w, (size_t) max_e * H * 4));
        CK(hipMalloc(&sc4, exl3_moe_grouped_scratch_bytes(desc, max_e)));
        std::vector<float> x4((size_t) T4 * H); for (auto& v : x4) v = dist(rng) * 0.5f;
        CK(hipMemcpy(d_x4w, x4.data(), x4.size() * 4, hipMemcpyHostToDevice));
        for (int i = 0; i < NP; ++i) {
            auto& p = plans[i];
            CK(hipMemcpy(d_gp + (size_t) i * max_g, p.gp.data(), 8 * p.ng, hipMemcpyHostToDevice));
            CK(hipMemcpy(d_gs + (size_t) i * (max_g + 1), p.gs.data(), 4 * p.gs.size(), hipMemcpyHostToDevice));
            CK(hipMemcpy(d_ng + i, &p.ng, 4, hipMemcpyHostToDevice));
            CK(hipMemcpy(d_tok + (size_t) i * max_e, p.tok.data(), 4 * p.tok.size(), hipMemcpyHostToDevice));
            CK(hipMemcpy(d_dst + (size_t) i * max_e, p.dst.data(), 4 * p.dst.size(), hipMemcpyHostToDevice));
        }
        // parity of plan 0 (grouped, max_rows 4) against the CPU FFN
        {
            auto& p = plans[0];
            CK(hipMemset(d_o4w, 0, (size_t) max_e * H * 4));
            if (!exl3_moe_grouped(d_gp, d_gs, d_ng, d_dst, d_tok, (int) p.tok.size(), desc, d_x4w, H, d_o4w, H, sc4, nullptr, 4)) {
                std::printf("FAIL window grouped refused\n"); fail = 1;
            }
            CK(hipDeviceSynchronize());
            std::vector<float> o((size_t) p.tok.size() * H), cpu(H);
            std::vector<uint8_t> hb(desc.blob_bytes);
            CK(hipMemcpy(o.data(), d_o4w, o.size() * 4, hipMemcpyDeviceToHost));
            double worst_w = 0;
            for (int g = 0; g < p.ng; ++g) {
                CK(hipMemcpy(hb.data(), (const void*) p.gp[g], desc.blob_bytes, hipMemcpyDeviceToHost));
                for (int e = p.gs[g]; e < p.gs[g + 1]; ++e) {
                    exl3_expert_ffn(desc, hb.data(), x4.data() + (size_t) p.tok[e] * H, 1, cpu.data());
                    worst_w = std::max(worst_w, rel(o.data() + (size_t) p.dst[e] * H, cpu.data(), H));
                }
            }
            if (worst_w > 1e-4) { std::printf("FAIL window grouped rel=%.3e\n", worst_w); fail = 1; }
            std::printf("decode window: %d entries, %d groups, worst rel %.2e\n", (int) p.tok.size(), p.ng, worst_w);
        }
        int it = 0;
        for (int mr : {4, 0}) {
            const float ms = time_ms([&] {
                const int i = it++ % NP;
                exl3_moe_grouped(d_gp + (size_t) i * max_g, d_gs + (size_t) i * (max_g + 1), d_ng + i, d_dst + (size_t) i * max_e,
                                 d_tok + (size_t) i * max_e, (int) plans[i].tok.size(), desc, d_x4w, H, d_o4w, H, sc4, nullptr, mr); }, 40);
            std::printf("decode window (4 tokens x 10 experts, %.1f distinct of 448): max_rows %d %.4f ms per layer (%.0f GB/s of distinct blobs)\n",
                        distinct, mr, ms, distinct * desc.blob_bytes / ms / 1e6);
        }
        (void) hipFree(d_big);
    }

    // ---------------- shared expert (direct matrices) ----------------
    {
        const std::string pre = P + "5.mlp.shared_expert.";
        Exl3Linear Lg = model.linear(pre + "gate_proj"), Lu = model.linear(pre + "up_proj"), Ld = model.linear(pre + "down_proj");
        Exl3Group grp; grp.gate = mat(Lg); grp.up = mat(Lu); grp.down = mat(Ld);
        strata::core::Exl3ExpertDesc sd;
        strata::core::exl3_expert_layout(H, Lg.out(), Lg.bits, 0, Lg.cb, sd);
        std::vector<uint8_t> blob(sd.blob_bytes);
        const strata::core::Exl3RoleDesc* rr[3] = {&sd.gate, &sd.up, &sd.down};
        const Exl3Linear* Ls[3] = {&Lg, &Lu, &Ld};
        for (int r = 0; r < 3; ++r) {
            std::memcpy(blob.data() + rr[r]->trellis_off, Ls[r]->trellis, rr[r]->trellis_bytes());
            std::memcpy(blob.data() + rr[r]->suh_off, Ls[r]->suh, rr[r]->suh_bytes());
            std::memcpy(blob.data() + rr[r]->svh_off, Ls[r]->svh, rr[r]->svh_bytes());
        }
        std::vector<float> cpu(H), g(H);
        exl3_expert_ffn(sd, blob.data(), x.data(), 1, cpu.data());
        void* s2; CK(hipMalloc(&s2, exl3_moe_scratch_bytes(sd, 1)));
        if (!exl3_ffn_mats_fused(grp, d_x, 1, d_out, s2, nullptr)) { std::printf("FAIL shared refused\n"); fail = 1; }
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(g.data(), d_out, H * 4, hipMemcpyDeviceToHost));
        const double er = rel(g.data(), cpu.data(), H);
        const float ms = time_ms([&] { exl3_ffn_mats_fused(grp, d_x, 1, d_out, s2, nullptr); }, 20);
        std::printf("shared expert (K%d) rel=%.2e  %.3f ms\n", Lg.bits, er, ms);
        if (er > 1e-4) { std::printf("FAIL shared rel=%.3e\n", er); fail = 1; }
        {   // 4 rows over one decode: each row against its CPU FFN
            const int T4 = 4;
            std::vector<float> x4((size_t) T4 * H);
            for (auto& v : x4) v = dist(rng) * 0.5f;
            float *d_x4, *d_o4; void* s4;
            CK(hipMalloc(&d_x4, x4.size() * 4)); CK(hipMalloc(&d_o4, x4.size() * 4)); CK(hipMalloc(&s4, exl3_moe_scratch_bytes(sd, T4)));
            CK(hipMemcpy(d_x4, x4.data(), x4.size() * 4, hipMemcpyHostToDevice));
            if (!exl3_ffn_mats_fused(grp, d_x4, T4, d_o4, s4, nullptr)) { std::printf("FAIL shared 4 rows refused\n"); fail = 1; }
            CK(hipDeviceSynchronize());
            std::vector<float> o4(x4.size());
            CK(hipMemcpy(o4.data(), d_o4, o4.size() * 4, hipMemcpyDeviceToHost));
            double w4 = 0;
            for (int t = 0; t < T4; ++t) {
                std::vector<float> c(H);
                exl3_expert_ffn(sd, blob.data(), x4.data() + (size_t) t * H, 1, c.data());
                w4 = std::max(w4, rel(o4.data() + (size_t) t * H, c.data(), H));
            }
            const float ms4 = time_ms([&] { exl3_ffn_mats_fused(grp, d_x4, T4, d_o4, s4, nullptr); }, 20);
            std::printf("shared expert 4 rows: worst rel %.2e  %.3f ms (1 row %.3f ms)\n", w4, ms4, ms);
            if (w4 > 1e-4) { std::printf("FAIL shared 4 rows rel=%.3e\n", w4); fail = 1; }
            (void) hipFree(d_x4); (void) hipFree(d_o4); (void) hipFree(s4);
        }
        freemat(grp.gate); freemat(grp.up); freemat(grp.down); (void) hipFree(s2);
    }
    // ---------------- full reconstruction for the prompt GEMMs ([out][in] fp16) vs the CPU reconstruct ----------------
    {
        auto check_recon = [&](const std::string& name, int out0, int out_rows) {
            Exl3Linear L = model.linear(name);
            Exl3Mat m = mat(L);
            const int k = L.in(), n = L.out();
            std::vector<uint16_t> cpu((size_t) k * n);   // [in][out]
            exl3_reconstruct_weight(L.trellis, L.ki, L.nj, L.bits, (Exl3Codebook) L.cb, L.suh, L.svh, cpu.data(), L.frac);
            uint16_t* d_o; CK(hipMalloc(&d_o, (size_t) out_rows * k * 2));
            if (!exl3_reconstruct_f16(m.trellis, m.suh, m.svh, m.ki, m.nj, m.bits, m.cb, m.frac, out0, out_rows, d_o, k, nullptr)) {
                std::printf("FAIL recon %s refused\n", name.c_str()); fail = 1; return;
            }
            CK(hipDeviceSynchronize());
            std::vector<uint16_t> gpu((size_t) out_rows * k);
            CK(hipMemcpy(gpu.data(), d_o, gpu.size() * 2, hipMemcpyDeviceToHost));
            auto hf = [](uint16_t h) { _Float16 f; std::memcpy(&f, &h, 2); return (double) (float) f; };
            double num = 0, den = 0; long exact = 0;
            for (int j = 0; j < out_rows; ++j)
                for (int i = 0; i < k; ++i) {
                    const uint16_t g = gpu[(size_t) j * k + i], c = cpu[(size_t) i * n + out0 + j];
                    const double dg = hf(g) - hf(c);
                    num += dg * dg; den += hf(c) * hf(c); exact += g == c;
                }
            const float ms = time_ms([&] { exl3_reconstruct_f16(m.trellis, m.suh, m.svh, m.ki, m.nj, m.bits, m.cb, m.frac,
                                                                out0, out_rows, d_o, k, nullptr); }, 10);
            const double er = std::sqrt(num / den);
            std::printf("recon %-50s out[%d,%d) rel=%.2e  fp16-identical %.2f%%  %.3f ms\n", name.c_str(), out0, out0 + out_rows,
                        er, 100.0 * exact / ((double) out_rows * k), ms);
            if (er > 1e-3) { std::printf("FAIL recon %s rel=%.3e\n", name.c_str(), er); fail = 1; }
            (void) hipFree(d_o); freemat(m);
        };
        check_recon(P + "5.mlp.shared_expert.gate_proj", 0, 640);
        check_recon(P + "0.linear_attn.out_proj", 0, 2560);
        check_recon(P + "3.self_attn.q_proj", 4096, 2048);
        // a routed expert from its blob: gate/up interleaved + down, against the CPU reconstruct of each role
        std::vector<uint8_t> blob(desc.blob_bytes);
        if (!rd.copy_blob(30, 77, blob.data())) { std::printf("FAIL copy_blob\n"); return 1; }
        uint8_t* d_blob; CK(hipMalloc(&d_blob, blob.size()));
        CK(hipMemcpy(d_blob, blob.data(), blob.size(), hipMemcpyHostToDevice));
        uint16_t *d_gu, *d_dn; CK(hipMalloc(&d_gu, (size_t) 2 * FF * H * 2)); CK(hipMalloc(&d_dn, (size_t) H * FF * 2));
        if (!exl3_reconstruct_expert_f16(d_blob, desc, d_gu, d_dn, nullptr)) { std::printf("FAIL expert recon refused\n"); fail = 1; }
        CK(hipDeviceSynchronize());
        std::vector<uint16_t> gu((size_t) 2 * FF * H), dn((size_t) H * FF);
        CK(hipMemcpy(gu.data(), d_gu, gu.size() * 2, hipMemcpyDeviceToHost));
        CK(hipMemcpy(dn.data(), d_dn, dn.size() * 2, hipMemcpyDeviceToHost));
        const strata::core::Exl3RoleDesc* rr[3] = {&desc.gate, &desc.up, &desc.down};
        double worst_e = 0;
        for (int r = 0; r < 3; ++r) {
            const auto& rdsc = *rr[r];
            const int k = rdsc.in(), n = rdsc.out();
            std::vector<uint16_t> cpu((size_t) k * n);
            exl3_reconstruct_weight((const uint16_t*) (blob.data() + rdsc.trellis_off), rdsc.ki, rdsc.nj, rdsc.bits,
                                    (Exl3Codebook) rdsc.cb, (const uint16_t*) (blob.data() + rdsc.suh_off),
                                    (const uint16_t*) (blob.data() + rdsc.svh_off), cpu.data(), rdsc.frac);
            double num = 0, den = 0;
            auto hf = [](uint16_t h) { _Float16 f; std::memcpy(&f, &h, 2); return (double) (float) f; };
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < k; ++i) {
                    const uint16_t g = r == 2 ? dn[(size_t) j * k + i] : gu[(size_t) (2 * j + r) * k + i];
                    const double dg = hf(g) - hf(cpu[(size_t) i * n + j]);
                    num += dg * dg; den += hf(cpu[(size_t) i * n + j]) * hf(cpu[(size_t) i * n + j]);
                }
            worst_e = std::max(worst_e, std::sqrt(num / den));
        }
        const float ms = time_ms([&] { exl3_reconstruct_expert_f16(d_blob, desc, d_gu, d_dn, nullptr); }, 10);
        std::printf("recon expert L30 E77 (gate/up interleaved + down) worst rel %.2e  %.3f ms\n", worst_e, ms);
        if (worst_e > 1e-3) { std::printf("FAIL expert recon rel=%.3e\n", worst_e); fail = 1; }
        (void) hipFree(d_blob); (void) hipFree(d_gu); (void) hipFree(d_dn);
    }
    // ---------------- prompt-path group kernel (WMMA on the decoded trellis) vs the CPU expert FFN ----------------
    if (exl3_prefill_fused_supported(desc)) {
        const int ng = 16;
        const int nrs[ng] = {1, 5, 16, 17, 63, 64, 65, 130, 2, 31, 33, 7, 120, 96, 11, 200};
        std::vector<int> o(ng), nr(nrs, nrs + ng);
        int R = 0;
        for (int i = 0; i < ng; ++i) { o[i] = R; R += nrs[i]; }
        std::vector<uint16_t> xs16((size_t) R * H);
        std::vector<float> xsf((size_t) R * H);
        for (size_t i = 0; i < xs16.size(); ++i) {
            const _Float16 hv = (_Float16) (dist(rng) * 0.5f);
            std::memcpy(&xs16[i], &hv, 2);
            xsf[i] = (float) hv;
        }
        uint16_t *d_xs, *d_hr; float* d_y;
        CK(hipMalloc(&d_xs, xs16.size() * 2)); CK(hipMalloc(&d_hr, (size_t) R * FF * 2)); CK(hipMalloc(&d_y, (size_t) R * H * 4));
        CK(hipMemcpy(d_xs, xs16.data(), xs16.size() * 2, hipMemcpyHostToDevice));
        std::vector<const uint8_t*> bl(ng);
        for (int i = 0; i < ng; ++i) bl[i] = d_cache + (size_t) i * stride;
        if (!exl3_moe_prefill_group(bl.data(), o.data(), nr.data(), ng, desc, d_xs, (uint16_t*) d_y, d_hr, d_y, nullptr)) {
            std::printf("FAIL prefill group refused\n"); fail = 1;
        } else {
            CK(hipDeviceSynchronize());
            std::vector<float> y((size_t) R * H);
            CK(hipMemcpy(y.data(), d_y, y.size() * 4, hipMemcpyDeviceToHost));
            double worst_p = 0, sum_p = 0; int np = 0;
            for (int i = 0; i < ng; ++i)
                for (int r = 0; r < nrs[i]; r += (nrs[i] > 8 ? 7 : 1)) {
                    std::vector<float> cpu(H);
                    exl3_expert_ffn(desc, host_cache.data() + (size_t) i * stride, xsf.data() + (size_t) (o[i] + r) * H, 1, cpu.data());
                    const double er = rel(y.data() + (size_t) (o[i] + r) * H, cpu.data(), H);
                    worst_p = std::max(worst_p, er); sum_p += er; ++np;
                }
            // a realistic group: 64 experts x 120 rows (the 16 blobs four times)
            const int ng2 = 64, R2 = ng2 * 120;
            std::vector<int> o2(ng2), nr2(ng2, 120);
            std::vector<const uint8_t*> bl2(ng2);
            for (int i = 0; i < ng2; ++i) { o2[i] = i * 120; bl2[i] = bl[i % ng]; }
            uint16_t *d_xs2, *d_hr2; float* d_y2;
            CK(hipMalloc(&d_xs2, (size_t) R2 * H * 2)); CK(hipMalloc(&d_hr2, (size_t) R2 * FF * 2)); CK(hipMalloc(&d_y2, (size_t) R2 * H * 4));
            CK(hipMemset(d_xs2, 0, (size_t) R2 * H * 2));
            const float ms = time_ms([&] { exl3_moe_prefill_group(bl2.data(), o2.data(), nr2.data(), ng2, desc, d_xs2, (uint16_t*) d_y2, d_hr2, d_y2, nullptr); }, 10);
            const double flop = 2.0 * R2 * (3.0 * H * FF);
            std::printf("prefill group (16 experts, %d rows, edges): worst rel %.2e mean %.2e over %d rows; 64x120 rows %.3f ms "
                        "(%.1f TFLOPS, %.4f ms per expert)\n", R, worst_p, sum_p / np, np, ms, flop / ms / 1e9, ms / ng2);
            for(int rows: {1, 4, 8, 16, 24, 32, 48, 64, 96, 120}) {
                for(int i=0;i<ng2;++i){o2[i]=i*rows;nr2[i]=rows;}
                const float t=time_ms([&]{exl3_moe_prefill_group(bl2.data(),o2.data(),nr2.data(),ng2,desc,d_xs2,(uint16_t*)d_y2,d_hr2,d_y2,nullptr);},20);
                std::printf("tile_sweep 64x%d %.4f ms\n",rows,t);
            }
            if (worst_p > 5e-3) { std::printf("FAIL prefill group rel=%.3e\n", worst_p); fail = 1; }
            (void) hipFree(d_xs2); (void) hipFree(d_hr2); (void) hipFree(d_y2);
        }
        (void) hipFree(d_xs); (void) hipFree(d_hr); (void) hipFree(d_y);
    } else {
        std::printf("prefill group: not supported on this device/descriptor\n");
    }
    // ---------------- dense WMMA GEMM (many rows) vs the fused GEMV rows ----------------
    for (const std::string& name : {std::string("mtp.fc_hidden"), std::string("mtp.fc_embedding"), std::string("mtp.layers.0.self_attn.k_proj"), std::string("mtp.layers.0.self_attn.o_proj")}) {
        Exl3Linear L = model.linear(name);
        Exl3Mat m = mat(L);
        if (!exl3_dense_wmma_supported(m)) { std::printf("dense wmma %s: not supported (K%d cb%d)\n", name.c_str(), m.bits, m.cb); freemat(m); continue; }
        const int k = m.in(), n = m.out(), rows = 200;
        std::vector<float> xh((size_t) rows * k);
        for (auto& v : xh) v = dist(rng) * 0.5f;
        float *d_xx, *d_ya, *d_yb, *d_s1, *d_s2; uint16_t* d_xr;
        CK(hipMalloc(&d_xx, xh.size() * 4)); CK(hipMalloc(&d_ya, (size_t) rows * n * 4)); CK(hipMalloc(&d_yb, (size_t) rows * n * 4));
        CK(hipMalloc(&d_s1, (size_t) rows * k * 4)); CK(hipMalloc(&d_s2, (size_t) rows * n * 4)); CK(hipMalloc(&d_xr, (size_t) rows * k * 2));
        CK(hipMemcpy(d_xx, xh.data(), xh.size() * 4, hipMemcpyHostToDevice));
        exl3_gemv_fused_rows_f32(d_xx, k, rows, m, d_ya, n, d_s1, d_s2, nullptr);
        const bool okw = exl3_dense_wmma_f32(d_xx, k, rows, m, d_yb, n, d_xr, nullptr);
        CK(hipDeviceSynchronize());
        std::vector<float> ya((size_t) rows * n), yb((size_t) rows * n);
        CK(hipMemcpy(ya.data(), d_ya, ya.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(yb.data(), d_yb, yb.size() * 4, hipMemcpyDeviceToHost));
        const double er = rel(yb.data(), ya.data(), (int) ya.size());
        const float ms_w = time_ms([&] { exl3_dense_wmma_f32(d_xx, k, rows, m, d_yb, n, d_xr, nullptr); }, 10);
        const float ms_g = time_ms([&] { exl3_gemv_fused_rows_f32(d_xx, k, rows, m, d_ya, n, d_s1, d_s2, nullptr); }, 10);
        std::printf("dense wmma %-48s %d rows rel=%.2e  wmma %.3f ms vs gemv rows %.3f ms\n", name.c_str(), rows, er, ms_w, ms_g);
        if (!okw || er > 2e-3) { std::printf("FAIL dense wmma %s rel=%.3e\n", name.c_str(), er); fail = 1; }
        (void) hipFree(d_xx); (void) hipFree(d_ya); (void) hipFree(d_yb); (void) hipFree(d_s1); (void) hipFree(d_s2); (void) hipFree(d_xr);
        freemat(m);
    }
    std::printf("dense worst rel %.2e\n", worst_dense);
    std::printf("EXL3 fused parity: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
