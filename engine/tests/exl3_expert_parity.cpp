// tests/exl3_expert_parity.cpp - P2: the EXL3 expert-blob compute adapter (exl3_expert.cpp) against
// an independent reconstruct-and-matmul reference, on REAL experts packed into the canonical blob.
// Proves the blob layout/offsets + FFN composition (silu(gate)*up -> down, unweighted) are correct.
// The decode itself is anchored bit-exact by exl3_cpu_parity vs the radiance oracle.  CPU only.
#include "strata/artifact/exl3_model.hpp"
#include "strata/core/exl3_format.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include "strata/kernels/cpu/exl3_expert.hpp"
#include "exl3_ref/exl3_decode.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata;
using namespace strata::core;
using namespace strata::kernels::cpu;

namespace {
float h2f(uint16_t h) { return exl3_half_to_float(h); }

// Pack one real expert's nine planes into the canonical blob layout.
std::vector<uint8_t> pack_blob(const Exl3Model& m, int layer, int expert, const Exl3ExpertDesc& d) {
    std::vector<uint8_t> blob(d.blob_bytes);
    const char* rn[3] = {"gate_proj", "up_proj", "down_proj"};
    const Exl3RoleDesc* rd[3] = {&d.gate, &d.up, &d.down};
    for (int r = 0; r < 3; ++r) {
        const std::string base = "model.language_model.layers." + std::to_string(layer) +
                                 ".mlp.experts." + std::to_string(expert) + "." + rn[r];
        Exl3Linear L = m.linear(base);
        std::memcpy(blob.data() + rd[r]->trellis_off, L.trellis, rd[r]->trellis_bytes());
        std::memcpy(blob.data() + rd[r]->suh_off, L.suh, rd[r]->suh_bytes());
        std::memcpy(blob.data() + rd[r]->svh_off, L.svh, rd[r]->svh_bytes());
    }
    return blob;
}

// Independent reference: reconstruct each W (fp16) then x@Wg, x@Wu, silu, @Wd in f32.
void ref_ffn(const Exl3Model& m, int layer, int expert, const float* x, int nt, int H, int FF,
             std::vector<float>& out) {
    const char* rn[3] = {"gate_proj", "up_proj", "down_proj"};
    std::vector<uint16_t> W[3];
    int dims[3][2];
    for (int r = 0; r < 3; ++r) {
        const std::string base = "model.language_model.layers." + std::to_string(layer) +
                                 ".mlp.experts." + std::to_string(expert) + "." + rn[r];
        Exl3Linear L = m.linear(base);
        dims[r][0] = L.in(); dims[r][1] = L.out();
        W[r].resize((size_t)L.in() * L.out());
        exl3_reconstruct_weight(L.trellis, L.ki, L.nj, L.bits, (Exl3Codebook)L.cb, L.suh, L.svh,
                                W[r].data(), L.frac);
    }
    std::vector<float> g((size_t)nt * FF), u((size_t)nt * FF), h((size_t)nt * FF);
    for (int t = 0; t < nt; ++t)
        for (int j = 0; j < FF; ++j) {
            float ga = 0, ua = 0;
            for (int i = 0; i < H; ++i) {
                float xv = x[(size_t)t * H + i];
                ga += xv * h2f(W[0][(size_t)i * FF + j]);
                ua += xv * h2f(W[1][(size_t)i * FF + j]);
            }
            g[(size_t)t * FF + j] = ga; u[(size_t)t * FF + j] = ua;
            h[(size_t)t * FF + j] = (ga / (1.0f + std::exp(-ga))) * ua;
        }
    out.assign((size_t)nt * H, 0.0f);
    for (int t = 0; t < nt; ++t)
        for (int j = 0; j < H; ++j) {
            float acc = 0;
            for (int i = 0; i < FF; ++i) acc += h[(size_t)t * FF + i] * h2f(W[2][(size_t)i * H + j]);
            out[(size_t)t * H + j] = acc;
        }
}

double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - b[i]; num += d * d; den += (double)b[i] * b[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: exl3_expert_parity <model-dir>\n"); return 2; }
    Exl3Model model(argv[1]);
    Exl3ExpertDesc d;
    if (!exl3_expert_layout(2560, 640, 4, 0, kExl3CbMul1, d)) { std::printf("layout fail\n"); return 1; }
    const int H = 2560, FF = 640;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int layers[] = {0, 1, 11, 23, 35, 47};
    const int experts[] = {0, 7, 255, 511};
    int fail = 0, n = 0; double worst = 0;
    for (int l : layers) for (int e : experts) {
        auto blob = pack_blob(model, l, e, d);
        for (int nt : {1, 2, 4}) {
            std::vector<float> x((size_t)nt * H);
            for (auto& v : x) v = dist(rng);
            std::vector<float> y((size_t)nt * H), ref;
            if (!exl3_expert_ffn(d, blob.data(), x.data(), nt, y.data())) {
                std::printf("FAIL ffn L%d E%d nt%d\n", l, e, nt); fail = 1; continue;
            }
            ref_ffn(model, l, e, x.data(), nt, H, FF, ref);
            double er = rel_err(y, ref);
            if (er > worst) worst = er;
            if (er > 5e-3) { std::printf("FAIL L%d E%d nt%d rel=%.3e\n", l, e, nt, er); fail = 1; }
            ++n;
        }
        // row-range seam: gu_rows full + down_rows full must reproduce the FFN intermediate/output
        {
            int nt = 2;
            std::vector<float> x((size_t)nt * H);
            for (auto& v : x) v = dist(rng);
            std::vector<float> ff((size_t)nt * FF, -1.0f), y((size_t)nt * H), y2((size_t)nt * H);
            exl3_gu_rows(d, blob.data(), x.data(), nt, ff.data(), 0, FF);
            exl3_down_rows(d, blob.data(), ff.data(), nt, y.data(), 0, H);
            exl3_expert_ffn(d, blob.data(), x.data(), nt, y2.data());
            double er = rel_err(y, y2);
            if (er > 1e-6) { std::printf("FAIL rowseam L%d E%d rel=%.3e\n", l, e, er); fail = 1; }
        }
    }
    std::printf("expert FFN probes=%d worst rel=%.3e (adapter vs reconstruct reference)\n", n, worst);
    std::printf("P2 expert-blob compute: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}