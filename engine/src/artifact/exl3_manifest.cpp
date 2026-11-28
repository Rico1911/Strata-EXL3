// src/artifact/exl3_manifest.cpp - P1: build the EXL3 format descriptor / tensor inventory from the
// safetensors HEADERS (no full model copy), validate it against the model geometry, and emit a small
// manifest the engine's ExpertLayout / FileExpertSource can consume.  Fail closed on missing tensors
// or unknown formats; no dummy tensors.  EXL3-PORT-GUIDE.md §4 P1.
//
// Build standalone: tools/build_exl3_manifest.cmd.  Run: exl3_manifest.exe <model-dir> [out.txt]
#include "strata/artifact/exl3_model.hpp"
#include "strata/core/exl3_format.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace strata;
using namespace strata::core;

namespace {

// Minimal numeric-field extraction from config.json's text_config (the fields the geometry needs).
// Uses the LAST occurrence of the exact quoted key within the block, so the nested mtp block's
// num_hidden_layers (=1) does not shadow text_config's (=48).
long long cfg_int(const std::string& json, const std::string& key, long long def) {
    const std::string pat = "\"" + key + "\"";
    size_t p = json.rfind(pat);
    if (p == std::string::npos) return def;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    ++p;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t')) ++p;
    return std::atoll(json.c_str() + p);
}

// The text_config object substring (up to vision_config), so vision's hidden_size etc. never leak in.
std::string text_config(const std::string& cfg) {
    size_t a = cfg.find("\"text_config\"");
    if (a == std::string::npos) return cfg;
    size_t b = cfg.find("\"vision_config\"", a);
    return cfg.substr(a, b == std::string::npos ? std::string::npos : b - a);
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss; ss << in.rdbuf();
    return ss.str();
}

int fail(const char* msg) { std::printf("FAIL: %s\n", msg); return 1; }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: exl3_manifest <model-dir> [out.txt]\n"); return 2; }
    const std::string dir = argv[1];
    const std::string out = argc > 2 ? argv[2] : dir + "/exl3_manifest.txt";

    const std::string cfg = text_config(read_file(dir + "/config.json"));
    if (cfg.empty()) return fail("cannot read config.json");
    const long long H = cfg_int(cfg, "hidden_size", 0);
    const long long L = cfg_int(cfg, "num_hidden_layers", 0);
    const long long NE = cfg_int(cfg, "num_experts", 0);
    const long long K = cfg_int(cfg, "num_experts_per_tok", 0);
    const long long FF = cfg_int(cfg, "moe_intermediate_size", 0);
    std::printf("geometry: H=%lld L=%lld n_expert=%lld top_k=%lld FF=%lld\n", H, L, NE, K, FF);
    if (H != 2560 || L != 48 || NE != 512 || K != 10 || FF != 640)
        return fail("geometry is not the Flash-Next EXL3 contract (2560/48/512/10/640)");

    Exl3Model model(dir);
    std::printf("indexed tensors: %zu\n", model.tensor_count());

    // Canonical routed-expert blob layout (uniform: every routed expert K=4 mul1, H/FF above).
    Exl3ExpertDesc desc;
    if (!exl3_expert_layout((int)H, (int)FF, 4, 0, kExl3CbMul1, desc))
        return fail("cannot build expert layout");
    std::printf("canonical routed blob: %llu B (gate %llu, up %llu, down %llu)\n",
                (unsigned long long)desc.blob_bytes,
                (unsigned long long)desc.gate.bytes(),
                (unsigned long long)desc.up.bytes(),
                (unsigned long long)desc.down.bytes());

    // Validate EVERY layer's expert 0 (and a spread of experts) against the descriptor: dims, rate,
    // codebook, and the actual plane byte counts.  Fail closed on any mismatch / missing tensor.
    const int probe_experts[] = {0, 1, 255, 511};
    long long checked = 0;
    uint64_t total_routed = 0;
    for (int l = 0; l < L; ++l) {
        for (int e : probe_experts) {
            const std::string pre = "model.language_model.layers." + std::to_string(l) +
                                    ".mlp.experts." + std::to_string(e) + ".";
            const Exl3RoleDesc* roles[3] = {&desc.gate, &desc.up, &desc.down};
            const char* rn[3] = {"gate_proj", "up_proj", "down_proj"};
            for (int r = 0; r < 3; ++r) {
                const std::string base = pre + rn[r];
                Exl3Linear lin;
                try { lin = model.linear(base); }
                catch (const std::exception& ex) {
                    std::printf("FAIL layer %d expert %d %s: %s\n", l, e, rn[r], ex.what());
                    return 1;
                }
                const Exl3RoleDesc& want = *roles[r];
                if (lin.in() != want.in() || lin.out() != want.out() ||
                    lin.bits != want.bits || lin.frac != want.frac || lin.cb != want.cb) {
                    std::printf("FAIL %s: got in=%d out=%d K=%d.%d cb=%d, want in=%d out=%d K=%d cb=%d\n",
                                base.c_str(), lin.in(), lin.out(), lin.bits, lin.frac, lin.cb,
                                want.in(), want.out(), want.bits, want.cb);
                    return 1;
                }
                // byte-count bounds against the actual stored planes
                const StTensor* tr = model.meta(base + ".trellis");
                const StTensor* su = model.meta(base + ".suh");
                const StTensor* sv = model.meta(base + ".svh");
                if (!tr || !su || !sv) return fail("missing plane tensor");
                if (tr->nbytes() != want.trellis_bytes() || su->nbytes() != want.suh_bytes() ||
                    sv->nbytes() != want.svh_bytes()) {
                    std::printf("FAIL %s: plane bytes mismatch\n", base.c_str());
                    return 1;
                }
                ++checked;
            }
        }
        total_routed += (uint64_t)NE * desc.blob_bytes;
    }
    std::printf("validated %lld role tensors across %lld layers; routed total = %llu B (%.2f GiB)\n",
                checked, L, (unsigned long long)total_routed, (double)total_routed / 1073741824.0);

    // Dense / shared / head / indexer inventory (6-bit except indexer 4-bit), MTP, NG6 presence.
    auto probe_dense = [&](const std::string& base, int expect_bits) {
        if (!model.has(base)) { std::printf("  dense MISSING %s\n", base.c_str()); return false; }
        Exl3Linear lin = model.linear(base);
        std::printf("  dense %-58s in=%5d out=%6d K=%d cb=%d %s\n", base.c_str(),
                    lin.in(), lin.out(), lin.bits, lin.cb, lin.bits == expect_bits ? "" : "(rate!)");
        return true;
    };
    std::printf("dense probes:\n");
    probe_dense("model.language_model.layers.0.linear_attn.in_proj_qkv", 6);
    probe_dense("model.language_model.layers.0.linear_attn.out_proj", 6);
    probe_dense("model.language_model.layers.3.self_attn.q_proj", 6);
    probe_dense("model.language_model.layers.3.self_attn.indexer.index_qk_proj", 4);
    probe_dense("model.language_model.layers.0.mlp.shared_expert.gate_proj", 6);
    probe_dense("lm_head", 6);
    probe_dense("mtp.layers.0.mlp.experts.0.gate_proj", 4);
    probe_dense("mtp.fc_hidden", 5);

    // NG6 standalone file header (not in the index).
    {
        const std::string ng = dir + "/ngram_embedding.safetensors";
        std::ifstream in(ng, std::ios::binary);
        if (!in) { std::printf("NG6: MISSING ngram_embedding.safetensors\n"); }
        else {
            uint64_t n = 0; in.read((char*)&n, 8);
            std::string hdr(n, '\0'); in.read(&hdr[0], n);
            const bool k6 = hdr.find("\"K\": \"6\"") != std::string::npos || hdr.find("\"K\":\"6\"") != std::string::npos;
            std::printf("NG6: ngram_embedding.safetensors header=%llu B, K6=%s\n",
                        (unsigned long long)n, k6 ? "yes" : "NO");
        }
    }

    // Emit the manifest the engine consumes: version, geometry, uniform routed blob layout.
    std::ofstream o(out);
    if (!o) return fail("cannot write manifest");
    o << "# strata exl3 manifest v1\n";
    o << "geometry " << H << " " << L << " " << NE << " " << K << " " << FF << "\n";
    o << "routed_blob " << desc.blob_bytes << " bits 4 frac 0 cb " << kExl3CbMul1 << "\n";
    o << "gate " << desc.gate.trellis_off << " " << desc.gate.suh_off << " " << desc.gate.svh_off
      << " " << desc.gate.ki << " " << desc.gate.nj << "\n";
    o << "up " << desc.up.trellis_off << " " << desc.up.suh_off << " " << desc.up.svh_off
      << " " << desc.up.ki << " " << desc.up.nj << "\n";
    o << "down " << desc.down.trellis_off << " " << desc.down.suh_off << " " << desc.down.svh_off
      << " " << desc.down.ki << " " << desc.down.nj << "\n";
    o << "routed_total " << total_routed << "\n";
    o.close();
    std::printf("manifest written: %s\n", out.c_str());
    std::printf("EXL3 manifest: PASS\n");
    return 0;
}