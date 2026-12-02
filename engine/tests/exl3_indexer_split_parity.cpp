// tests/exl3_indexer_split_parity.cpp - the two deq indexer roles are column slices of ONE trellis.
//
// engine/src/core/exl3_dense.cpp stages `indexer.q_proj.weight` and `indexer.k_proj.weight` from the
// same checkpoint tensor (model.language_model.layers.N.self_attn.indexer.index_qk_proj) with
// Xf::SplitQ / Xf::SplitK: q takes out*4/5 columns starting at 0, k takes out/5 starting where q
// ends.  The loader reconstructs the full weight ONCE per tensor and slices both roles from it; it
// used to rebuild the full weight per role, exactly twice the reconstruct work.
//
// This test pins, on the real checkpoint, the invariants that make the shared reconstruct equivalent:
//   (1) the two column windows tile [0, out) exactly - q starts at 0, k starts where q ends, and the
//       two widths sum to out, so no column is dropped and none is produced twice;
//   (2) the BF16 table of each role, sliced from ONE shared reconstruct, is byte-identical to the
//       table of the former reconstruct-per-role path;
//   (3) the produced tables are non-trivial (no silent zero / NaN / Inf table).
//
// CPU only, real weights, no GPU.  Build with the EXL3 CPU codec and -ffp-contract=off (see BUILDING-EXL3.md).
// Run: exl3_indexer_split_parity.exe <model-dir>     (exit 0 only if every check passes)
#include "strata/artifact/exl3_model.hpp"
#include "strata/kernels/cpu/exl3.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using strata::Exl3Linear;
using strata::Exl3Model;
namespace cpu = strata::kernels::cpu;

namespace {

// the two conversions the deq caller uses, mirroring engine/src/core/exl3_dense.cpp:112-119
float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1F, man = h & 0x3FF, f;
    if (exp == 0) { if (!man) f = sign; else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; --exp; } man &= 0x3FF; f = sign | (exp << 23) | (man << 13); } }
    else if (exp == 0x1F) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float o; std::memcpy(&o, &f, 4); return o;
}
uint16_t f32_to_bf16(float v) { uint32_t f; std::memcpy(&f, &v, 4); return (uint16_t)(((f + 0x8000u) & 0xFFFF0000u) >> 16); }

// engine/src/core/exl3_dense.cpp:184-188: transposed slice into the indexer kernel's [oc][in] table.
void slice_bf16(const std::vector<uint16_t>& w, int in, int out, int c0, int oc, std::vector<uint16_t>& dst) {
    std::vector<float> engf((size_t)in * oc);
    for (int i = 0; i < in; ++i)
        for (int j = 0; j < oc; ++j) engf[(size_t)j * in + i] = f16_to_f32(w[(size_t)i * out + c0 + j]);
    dst.resize(engf.size());
    for (size_t i = 0; i < engf.size(); ++i) dst[i] = f32_to_bf16(engf[i]);
}

void reconstruct(const Exl3Linear& L, std::vector<uint16_t>& w) {
    w.assign((size_t)L.in() * L.out(), 0);
    cpu::exl3_reconstruct_weight(L.trellis, L.ki, L.nj, L.bits, (cpu::Exl3Codebook)L.cb, L.suh, L.svh,
                                 w.data());
}

// nonzero fraction and NaN/Inf count of a BF16 table
void table_stats(const std::vector<uint16_t>& t, size_t& nonzero, size_t& bad) {
    nonzero = 0; bad = 0;
    for (uint16_t v : t) {
        if (v & 0x7FFFu) ++nonzero;
        const uint16_t expo = (uint16_t)((v >> 7) & 0xFF);
        if (expo == 0xFF) ++bad;             // bf16 NaN / Inf exponent
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model-dir>\n", argv[0]);
        return 2;
    }
    Exl3Model model(argv[1]);
    int layers = 0, failed = 0, compared_bytes = 0;

    for (int l = 0; l < 128; ++l) {
        const std::string base = "model.language_model.layers." + std::to_string(l) +
                                 ".self_attn.indexer.index_qk_proj";
        if (!model.has(base)) continue;
        const Exl3Linear L = model.linear(base);
        ++layers;

        // the loader's split, verbatim (engine/src/core/exl3_dense.cpp:183)
        const int out = L.out();
        const int ocq = out * 4 / 5, c0q = 0;
        const int ock = out / 5, c0k = ocq;
        bool ok = true;
        if (c0q != 0 || c0k != ocq || ocq + ock != out) {
            std::printf("layer %2d FAIL tiling: q=[%d,%d) k=[%d,%d) out=%d\n", l, c0q, c0q + ocq, c0k,
                        c0k + ock, out);
            ok = false;
        }

        // (2) one shared reconstruct for both roles vs the former reconstruct-per-role path
        std::vector<uint16_t> full_shared, full_q, full_k, shared_q, shared_k, old_q, old_k;
        reconstruct(L, full_shared);
        slice_bf16(full_shared, L.in(), out, c0q, ocq, shared_q);
        slice_bf16(full_shared, L.in(), out, c0k, ock, shared_k);
        reconstruct(L, full_q);                       // what stage_role() did once per role
        slice_bf16(full_q, L.in(), out, c0q, ocq, old_q);
        reconstruct(L, full_k);
        slice_bf16(full_k, L.in(), out, c0k, ock, old_k);

        const bool q_same = shared_q.size() == old_q.size() &&
                            std::memcmp(shared_q.data(), old_q.data(), shared_q.size() * 2) == 0;
        const bool k_same = shared_k.size() == old_k.size() &&
                            std::memcmp(shared_k.data(), old_k.data(), shared_k.size() * 2) == 0;
        compared_bytes += (int)((shared_q.size() + shared_k.size()) * 2);

        // (3) non-trivial tables
        size_t nz_q = 0, bad_q = 0, nz_k = 0, bad_k = 0;
        table_stats(shared_q, nz_q, bad_q);
        table_stats(shared_k, nz_k, bad_k);
        const bool q_real = nz_q * 20 >= shared_q.size() * 19 && bad_q == 0;
        const bool k_real = nz_k * 20 >= shared_k.size() * 19 && bad_k == 0;
        if (!q_real || !k_real) {
            std::printf("layer %2d FAIL table sanity: q nonzero %zu/%zu bad %zu, k nonzero %zu/%zu bad %zu\n",
                        l, nz_q, shared_q.size(), bad_q, nz_k, shared_k.size(), bad_k);
            ok = false;
        }
        if (!q_same || !k_same) {
            std::printf("layer %2d FAIL parity: q %s, k %s\n", l, q_same ? "same" : "DIFFERENT",
                        k_same ? "same" : "DIFFERENT");
            ok = false;
        }
        std::printf("layer %2d %s in=%d out=%d q=%d@%d k=%d@%d bits=%d frac=%d cb=%d\n", l,
                    ok ? "PASS" : "FAIL", L.in(), out, ocq, c0q, ock, c0k, L.bits, L.frac, L.cb);
        if (!ok) ++failed;
    }

    if (layers == 0) {
        std::printf("FAIL no indexer index_qk_proj tensor found in %s\n", argv[1]);
        return 1;
    }
    std::printf("\n%d indexer tensors, %d compared bytes, %d failed\n", layers, compared_bytes, failed);
    std::printf("VERDICT: %s\n", failed == 0 ? "shared reconstruct is byte-identical and the split tiles the full width"
                                             : "FAILED");
    return failed == 0 ? 0 : 1;
}
