// hostple_parity.cpp - I-CPU-PLE discriminator: the hoisted NG6 host PLE row decoder must be
// BIT-EXACT against the untouched oracle for every tested ring/K/dim/bias case (D-CPU-02/03 handoff
// port to base 3d01e03e).  Compiled with the engine's own exl3.cpp.
#include "strata/kernels/cpu/exl3.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::kernels::cpu;

static unsigned long long rng_s = 0x243F6A8885A308D3ull;
static unsigned rnd() {
    rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17;
    return (unsigned)(rng_s >> 16);
}

int main() {
    std::vector<uint16_t> lut(65536), lut2(65536);
    exl3_codebook_lut(Exl3Codebook::Mul1, lut.data());
    for (int i = 0; i < 65536; ++i) lut2[i] = (uint16_t)rnd();   // adversarial LUT: every state distinct

    const int dims[] = {160, 320, 17, 18, 33, 16, 15, 8};        // 15/16/8 exercise delegation edges
    const int ks[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12};            // 9/12 must delegate to the oracle
    long cases = 0, bad = 0;
    std::vector<uint16_t> ring;
    std::vector<float> a(512), b(512), bias(512);
    for (int d : dims) for (int K : ks) {
        int total_bits = d * K;
        int words = 1 + (total_bits + 15) / 16;
        for (int pattern = 0; pattern < 6; ++pattern) {
            int reps = pattern < 2 ? 64 : 1;                       // random patterns: many rings
            for (int rep = 0; rep < reps; ++rep) {
                ring.assign(words, 0);
                ring[0] = (uint16_t)(rnd() & 0xFFFF);              // fp16 scale bit pattern (any value)
                for (int w = 1; w < words; ++w) {
                    uint32_t v;
                    if (pattern == 0) v = rnd();                                       // random
                    else if (pattern == 1) v = (rnd() & 1) ? 0xFFFF : 0x0000;          // random half-words
                    else if (pattern == 2) v = 0xFFFF;                                 // all ones
                    else if (pattern == 3) v = 0x0000;                                 // all zeros
                    else if (pattern == 4) v = 0xAAAA;                                 // alternating
                    else v = (w == 1 + ((total_bits * 3) / 4 / 16)) ? 0x8000 : 0;      // near the wrap edge
                    ring[w] = (uint16_t)v;
                }
                for (int i = 0; i < d; ++i) bias[i] = (float)((int64_t)rnd() - 2147483647 / 2) / 3.0f;
                for (int use_bias = 0; use_bias <= 1; ++use_bias) {
                    for (int li = 0; li < 2; ++li) {
                        const uint16_t* L = li ? lut2.data() : lut.data();
                        exl3_ngram_decode_row(ring.data(), K, L, d, use_bias ? bias.data() : nullptr, a.data());
                        exl3_ngram_decode_row_hoist(ring.data(), K, L, d, use_bias ? bias.data() : nullptr, b.data());
                        ++cases;
                        if (std::memcmp(a.data(), b.data(), (size_t)d * sizeof(float)) != 0) {
                            ++bad;
                            if (bad < 10) std::printf("MISMATCH dim=%d K=%d pattern=%d rep=%d lut=%d bias=%d\n",
                                                       d, K, pattern, rep, li, use_bias);
                        }
                    }
                }
            }
        }
    }
    // exact-NG6 production shape bulk check: dim=160, K=6, mul1 LUT, random rings x 512 rows batched timing
    {
        int d = 160, K = 6, words = 1 + (d * K + 15) / 16;
        std::vector<std::vector<uint16_t>> rows(16);
        for (auto& r : rows) { r.assign(words, 0); r[0] = (uint16_t)rnd(); for (int w = 1; w < words; ++w) r[w] = (uint16_t)rnd(); }
        for (int t = 0; t < 4096; ++t)
            for (auto& r : rows) { r[1 + (rnd() % (words - 1))] = (uint16_t)rnd();
                exl3_ngram_decode_row(r.data(), K, lut.data(), d, nullptr, a.data());
                exl3_ngram_decode_row_hoist(r.data(), K, lut.data(), d, nullptr, b.data());
                ++cases;
                if (std::memcmp(a.data(), b.data(), (size_t)d * sizeof(float)) != 0) ++bad; }
    }
    std::printf("hostple parity: cases=%ld mismatches=%ld -> %s\n", cases, bad, bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
