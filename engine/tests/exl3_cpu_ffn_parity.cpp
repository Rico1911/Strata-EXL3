// tests/exl3_cpu_ffn_parity.cpp - the fused CPU EXL3 expert FFN (exl3_expert_ffn) against the materializing
// reference (exl3_expert_ffn_reference) on REAL routed-expert blobs, plus per-expert timing.  CPU only.
#include "strata/kernels/cpu/exl3_expert.hpp"
#include "strata/artifact/exl3_blob_source.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
namespace strata::kernels::cpu { double exl3_cpu_gemv_check(const strata::core::Exl3ExpertDesc&, const uint8_t*, const float*, double*); }

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: exl3_cpu_ffn_parity <model-dir>\n"); return 2; }
    strata::Exl3BlobReader rd(argv[1]);
    if (!rd.ok()) { std::printf("FAIL reader\n"); return 1; }
    const auto& d = rd.desc();
    const int H = d.gate.in();
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint8_t> blob(d.blob_bytes);
    double worst = 0, t_fast = 0, t_ref = 0;
    int n = 0, fail = 0;
    for (int layer : {0, 13, 30, 47})
        for (int e : {1, 99, 300, 511}) {
            if (!rd.copy_blob(layer, e, blob.data())) { std::printf("FAIL copy\n"); return 1; }
            std::vector<float> x(H), a(H), b(H);
            for (auto& v : x) v = dist(rng) * 0.6f;
            auto t0 = std::chrono::steady_clock::now();
            const bool okf = strata::kernels::cpu::exl3_expert_ffn(d, blob.data(), x.data(), 1, a.data());
            auto t1 = std::chrono::steady_clock::now();
            const bool okr = strata::kernels::cpu::exl3_expert_ffn_reference(d, blob.data(), x.data(), 1, b.data());
            auto t2 = std::chrono::steady_clock::now();
            if (!okf || !okr) { std::printf("FAIL ffn refused\n"); return 1; }
            t_fast += std::chrono::duration<double, std::milli>(t1 - t0).count();
            t_ref += std::chrono::duration<double, std::milli>(t2 - t1).count();
            double num = 0, den = 0;
            for (int i = 0; i < H; ++i) { const double df = (double) a[i] - b[i]; num += df * df; den += (double) b[i] * b[i]; }
            const double rel = std::sqrt(num / den);
            if (rel > worst) worst = rel;
            if (rel > 1e-4) { std::printf("FAIL L%d E%d rel=%.3e\n", layer, e, rel); fail = 1; }
            // the two-phase block split must equal the whole-expert fused call bit for bit
            std::vector<float> h(d.gate.out()), c(H);
            for (int bb = 0; bb < d.gate.out() / 128; ++bb) strata::kernels::cpu::exl3_gu_block(d, blob.data(), x.data(), bb, h.data());
            for (int bb = 0; bb < H / 128; ++bb) strata::kernels::cpu::exl3_down_block(d, blob.data(), h.data(), bb, c.data());
            int diff = 0;
            for (int i = 0; i < H; ++i) diff += a[i] != c[i];
            if (diff) { std::printf("FAIL L%d E%d block split differs in %d values\n", layer, e, diff); fail = 1; }
            // the pool's finer split (gate / up blocks, then down blocks with silu inside) too
            std::vector<float> gu(2 * d.gate.out()), c2(H);
            for (int role = 0; role < 2; ++role)
                for (int bb = 0; bb < d.gate.out() / 128; ++bb)
                    strata::kernels::cpu::exl3_role_block(d, blob.data(), x.data(), role, bb, gu.data() + role * d.gate.out());
            for (int bb = 0; bb < H / 128; ++bb)
                strata::kernels::cpu::exl3_down_block_gu(d, blob.data(), gu.data(), gu.data() + d.gate.out(), bb, c2.data());
            diff = 0;
            for (int i = 0; i < H; ++i) diff += a[i] != c2[i];
            if (diff) { std::printf("FAIL L%d E%d role split differs in %d values\n", layer, e, diff); fail = 1; }
            // three rows sharing the expert (one decode): each row bit-identical to its own single-row result
            {
                std::vector<float> x2(H), x3(H);
                for (auto& v : x2) v = dist(rng) * 0.6f;
                for (auto& v : x3) v = dist(rng) * 0.6f;
                const float* xs[3] = {x.data(), x2.data(), x3.data()};
                std::vector<float> gm(3 * 2 * d.gate.out()), om(3 * H);
                for (int role = 0; role < 2; ++role)
                    for (int bb = 0; bb < d.gate.out() / 128; ++bb) {
                        float* raw[3] = {gm.data() + role * d.gate.out(), gm.data() + 2 * d.gate.out() + role * d.gate.out(),
                                         gm.data() + 4 * d.gate.out() + role * d.gate.out()};
                        strata::kernels::cpu::exl3_role_block_rows(d, blob.data(), xs, 3, role, bb, raw);
                    }
                for (int bb = 0; bb < H / 128; ++bb) {
                    const float* gs[3] = {gm.data(), gm.data() + 2 * d.gate.out(), gm.data() + 4 * d.gate.out()};
                    const float* us[3] = {gs[0] + d.gate.out(), gs[1] + d.gate.out(), gs[2] + d.gate.out()};
                    float* outs[3] = {om.data(), om.data() + H, om.data() + 2 * H};
                    strata::kernels::cpu::exl3_down_block_gu_rows(d, blob.data(), gs, us, 3, bb, outs);
                }
                int dm = 0;
                for (int r = 0; r < 3; ++r) {
                    std::vector<float> one(H);
                    strata::kernels::cpu::exl3_expert_ffn(d, blob.data(), xs[r], 1, one.data());
                    for (int i = 0; i < H; ++i) dm += one[i] != om[(size_t) r * H + i];
                }
                if (dm) { std::printf("FAIL L%d E%d 3-row group differs in %d values\n", layer, e, dm); fail = 1; }
            }
            {   // the AVX2 decode against the LUT decode: same values, only the f32 order may differ
                std::vector<float> xh(H);
                for (auto& v : xh) v = dist(rng);
                double vm = 0;
                const double md = strata::kernels::cpu::exl3_cpu_gemv_check(d, blob.data(), xh.data(), &vm);
                if (n == 0 || md / (vm + 1e-30) > 1e-5) std::printf("gemv check L%d E%d: max|avx2-lut| %.3e of max|v| %.3e\n", layer, e, md, vm);
            }
            ++n;
        }
    std::printf("cpu ffn: %d experts, worst rel %.2e, fused %.2f ms/expert, reference %.2f ms/expert (1 thread)\n", n,
                worst, t_fast / n, t_ref / n);
    std::printf("EXL3 CPU FFN parity: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
