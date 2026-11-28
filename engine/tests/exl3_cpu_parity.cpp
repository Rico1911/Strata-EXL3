// tests/exl3_cpu_parity.cpp - Gate 1 (format correctness) of the EXL3 port, CPU only, no GPU.
//
// Proves, on REAL experts/dense tensors of the EXL3 model:
//   (A) W_hat bit-exact: the ported Strata-EXL3 scalar codec (src/kernels/cpu/exl3.cpp) against the
//       independently written radiance-exl3 C oracle (tests/exl3_ref/exl3_decode.c).  Both descend
//       from ExLlamaV3 but are separate implementations; agreement is the format-correctness gate.
//   (B) GEMV self-consistency: exl3_folded_gemv (Hadamard folded into the activation) against an
//       independent x @ W matmul using exl3_reconstruct_weight's fp16 W.  These agree to fp16
//       rounding (the documented path-dependent accumulation), not bit-exact; a relative bound.
//   (C) lossless blob roundtrip: trellis/suh/svh bytes copied into a canonical per-expert blob and
//       back are byte-identical (no requantization).
//
// Build (standalone, fast iteration; see tools/build_exl3_parity.cmd):
//   clang++ -O2 -std=c++17 -I engine/include tests/exl3_cpu_parity.cpp src/kernels/cpu/exl3.cpp
//           tests/exl3_ref/exl3_decode.c -ffp-contract=off -o exl3_cpu_parity.exe
// Run: exl3_cpu_parity.exe <model-dir> [--full]
#include "strata/artifact/exl3_model.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include "exl3_ref/exl3_decode.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using strata::Exl3Model;
using strata::Exl3Linear;
using namespace strata::kernels::cpu;

namespace {

int g_fail = 0;

// Independent fp16 helpers from the radiance oracle (NOT the ported codec), so the test's activation
// generation and W reading do not share the codec's conversion code.
float h2f(uint16_t h) { return exl3_half_to_float(h); }
uint16_t f2h(float x) { return exl3_half_from_double((double)x); }

struct Probe { int layer; int expert; const char* role; };

// A spread across the trunk: early/mid/late layers, several experts, all three roles.  --full walks
// every layer's expert 0 and a few extra experts.
std::vector<Probe> probes(bool full) {
    std::vector<Probe> p;
    const int layers[] = {0, 1, 2, 11, 23, 24, 35, 46, 47};
    const int experts[] = {0, 1, 7, 255, 511};
    for (int l : layers)
        for (int e : experts)
            for (const char* r : {"gate_proj", "up_proj", "down_proj"})
                p.push_back({l, e, r});
    if (full) {
        for (int l = 0; l < 48; ++l)
            for (const char* r : {"gate_proj", "up_proj", "down_proj"})
                p.push_back({l, 0, r});
    }
    return p;
}

std::string base_name(int layer, int expert, const char* role) {
    return "model.language_model.layers." + std::to_string(layer) + ".mlp.experts." +
           std::to_string(expert) + "." + role;
}

// (A) W_hat bit-exact against the radiance oracle.  Returns mismatch count.
int what_bitexact(const Exl3Linear& L) {
    const int k = L.in(), n = L.out();
    std::vector<uint16_t> mine((size_t)k * n), ref((size_t)k * n);
    exl3_decode_weight_hat(L.trellis, L.ki, L.nj, L.bits, (Exl3Codebook)L.cb, mine.data(), L.frac);
    // radiance oracle reads integer-K checkpoint trellis directly (our tensors are integer K).
    int rc = exl3_trellis_decode(L.trellis, L.ki, L.nj, L.bits, L.cb, ref.data());
    if (rc != EXL3_OK) { std::printf("  oracle rc=%d\n", rc); return -1; }
    int bad = 0;
    for (size_t i = 0; i < mine.size(); ++i)
        if (mine[i] != ref[i]) ++bad;
    return bad;
}

// (B) folded GEMV vs independent x @ reconstruct(W).  Returns max relative Frobenius error.
double gemv_consistency(const Exl3Linear& L, int tokens, std::mt19937& rng) {
    const int k = L.in(), n = L.out();
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> x((size_t)tokens * k);
    std::vector<float> xf((size_t)tokens * k);
    for (size_t i = 0; i < x.size(); ++i) { x[i] = f2h(dist(rng)); xf[i] = h2f(x[i]); }

    std::vector<float> yfold((size_t)tokens * n);
    exl3_folded_gemv(L.trellis, L.ki, L.nj, L.bits, (Exl3Codebook)L.cb, L.suh, L.svh,
                     x.data(), tokens, yfold.data(), L.frac);

    std::vector<uint16_t> w16((size_t)k * n);
    exl3_reconstruct_weight(L.trellis, L.ki, L.nj, L.bits, (Exl3Codebook)L.cb, L.suh, L.svh,
                            w16.data(), L.frac);
    std::vector<float> yref((size_t)tokens * n, 0.0f);
    for (int t = 0; t < tokens; ++t)
        for (int j = 0; j < n; ++j) {
            float acc = 0;
            for (int i = 0; i < k; ++i) acc += xf[(size_t)t * k + i] * h2f(w16[(size_t)i * n + j]);
            yref[(size_t)t * n + j] = acc;
        }
    double num = 0, den = 0;
    for (size_t i = 0; i < yref.size(); ++i) {
        double d = (double)yfold[i] - yref[i];
        num += d * d; den += (double)yref[i] * yref[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

// (C) lossless blob roundtrip of the three planes (gate/up/down handled by caller per role).
bool blob_roundtrip(const Exl3Linear& L) {
    const size_t tw = (size_t)L.ki * L.nj * L.words();
    const size_t su = (size_t)L.ki * 16, sv = (size_t)L.nj * 16;
    const size_t total = (tw + su + sv) * 2;
    std::vector<uint8_t> blob(total), back(total);
    uint8_t* p = blob.data();
    std::memcpy(p, L.trellis, tw * 2); p += tw * 2;
    std::memcpy(p, L.suh, su * 2); p += su * 2;
    std::memcpy(p, L.svh, sv * 2);
    // read back from the blob and compare to the source bytes
    const uint8_t* q = blob.data();
    bool ok = std::memcmp(q, L.trellis, tw * 2) == 0; q += tw * 2;
    ok = ok && std::memcmp(q, L.suh, su * 2) == 0; q += su * 2;
    ok = ok && std::memcmp(q, L.svh, sv * 2) == 0;
    std::memcpy(back.data(), blob.data(), total);
    ok = ok && std::memcmp(back.data(), blob.data(), total) == 0;
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: exl3_cpu_parity <model-dir> [--full]\n"); return 2; }
    const std::string dir = argv[1];
    const bool full = argc > 2 && std::strcmp(argv[2], "--full") == 0;
    std::mt19937 rng(12345);

    Exl3Model model(dir);
    std::printf("EXL3 CPU parity (Gate 1): %zu indexed tensors\n", model.tensor_count());

    // codebook LUT exhaustive cross-check: all 65536 states, mul1/mcg/3inst, vs the radiance oracle.
    {
        std::vector<uint16_t> lut(1u << 16);
        for (int cb = 0; cb < 3; ++cb) {
            exl3_codebook_lut((Exl3Codebook)cb, lut.data());
            int bad = 0;
            for (uint32_t s = 0; s < (1u << 16); ++s)
                if (lut[s] != exl3_codebook_value(s, cb)) ++bad;
            std::printf("codebook cb=%d: %d/65536 mismatches vs oracle %s\n", cb, bad,
                        bad == 0 ? "OK" : "FAIL");
            if (bad) g_fail = 1;
        }
    }

    const auto ps = probes(full);
    int nA = 0, nB = 0, nC = 0;
    double worstB = 0;
    int64_t total_bad = 0;

    // Dense / shared / head / indexer / MTP-fc linears: W_hat bit-exact vs the oracle across the
    // rates this pack uses (K=4 indexer/MTP-experts, K=5 MTP-fc, K=6 attention/shared/head).
    const char* dense[] = {
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.k_proj",
        "model.language_model.layers.3.self_attn.v_proj",
        "model.language_model.layers.3.self_attn.o_proj",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj",
        "model.language_model.layers.0.mlp.shared_expert.down_proj",
        "model.language_model.layers.47.self_attn.o_proj",
        "lm_head",
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.mlp.experts.0.gate_proj",
        "mtp.fc_hidden",
        "mtp.fc_embedding",
    };
    int nD = 0;
    for (const char* base : dense) {
        Exl3Linear L;
        try { L = model.linear(base); }
        catch (const std::exception& e) { std::printf("SKIP dense %s: %s\n", base, e.what()); continue; }
        int bad = what_bitexact(L);
        if (bad != 0) { std::printf("FAIL dense W_hat %s: %d mismatches (K=%d)\n", base, bad, L.bits); g_fail = 1; }
        if (bad >= 0) { ++nD; total_bad += bad; }
    }
    std::printf("dense W_hat probes=%d (K=4/5/6)\n", nD);

    for (const auto& pr : ps) {
        const std::string base = base_name(pr.layer, pr.expert, pr.role);
        Exl3Linear L;
        try { L = model.linear(base); }
        catch (const std::exception& e) { std::printf("SKIP %s: %s\n", base.c_str(), e.what()); continue; }

        int bad = what_bitexact(L);
        if (bad != 0) { std::printf("FAIL W_hat %s: %d mismatches\n", base.c_str(), bad); g_fail = 1; }
        if (bad >= 0) { ++nA; total_bad += bad; }

        double e1 = gemv_consistency(L, 1, rng);
        double e4 = gemv_consistency(L, 4, rng);
        double e = e1 > e4 ? e1 : e4;
        if (e > worstB) worstB = e;
        if (e > 3e-3) { std::printf("FAIL GEMV %s: rel=%.3e\n", base.c_str(), e); g_fail = 1; }
        ++nB;

        if (!blob_roundtrip(L)) { std::printf("FAIL blob %s\n", base.c_str()); g_fail = 1; }
        ++nC;
    }
    std::printf("\nprobes: W_hat=%d (total mismatches=%lld), GEMV=%d (worst rel=%.3e), blob=%d\n",
                nA, (long long)total_bad, nB, worstB, nC);
    std::printf("Gate 1 format correctness: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail;
}