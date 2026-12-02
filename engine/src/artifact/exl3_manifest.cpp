// src/artifact/exl3_manifest.cpp - P1: build the EXL3 format descriptor / tensor inventory from the
// safetensors HEADERS (no full model copy), validate it against the model geometry, and emit a small
// manifest the engine's ExpertLayout / FileExpertSource can consume.  Fail closed on missing tensors
// or unknown formats; no dummy tensors.  EXL3-PORT-GUIDE.md §4 P1.
//
// Build standalone: tools/build_exl3_manifest.cmd.  Run: exl3_manifest.exe <model-dir> [out.txt]
#include "strata/artifact/exl3_dense_probe.hpp"
#include "strata/artifact/exl3_manifest_check.hpp"
#include "strata/artifact/exl3_model.hpp"
#include "strata/artifact/exl3_ngram_probe.hpp"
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

    // Validate EVERY routed expert of EVERY layer against the descriptor: dims, rate, codebook, and
    // the actual plane byte counts.  Fail closed on any mismatch / missing tensor.  A sample (the
    // former {0,1,255,511} probe set) could not certify the single uniform routed_blob layout this
    // program then declares for all NE experts: R01-6d19e79082e244dc#1.
    Exl3InventoryAudit audit;
    if (!exl3_audit_routed_inventory(model, (int)L, (int)NE, desc, audit)) {
        std::printf("FAIL %s\n", audit.error.c_str());
        return 1;
    }
    const long long checked = audit.checked;
    const uint64_t total_routed = (uint64_t)NE * desc.blob_bytes * (uint64_t)L;
    std::printf("validated %lld/%lld role tensors across %lld layers; routed total = %llu B (%.2f GiB)\n",
                checked, audit.expected, L, (unsigned long long)total_routed,
                (double)total_routed / 1073741824.0);

    // Dense / shared / head / indexer / MTP inventory: every one of the eight probes is REQUIRED at
    // its declared rate.  A missing tensor, a tensor the accessor refuses, or a different (bits,
    // frac) fails the manifest BEFORE the NG6 probe and before any manifest byte is written.
    // R01-5aa5e80da337e9fa#1 (canonical R01-fc7c3d3cb149c4e1#1): the probe results used to be
    // discarded, so a deficient pack still printed "EXL3 manifest: PASS".
    std::string dense_err;
    if (!exl3_probe_dense_required(model, dense_err))
        return fail("dense/MTP probe failed");

    // NG6 standalone file header (not in the index).  Required: the engine's PleTable::open_exl3 refuses
    // a pack whose K6 table is missing or malformed, so the manifest must not certify one.  The probe
    // bounds the header length before any allocation and derives K from the trellis width (R01-...-#3).
    const Exl3NgramProbe ng6 = exl3_probe_ng6_table(dir + "/ngram_embedding.safetensors");
    if (!ng6.ok) {
        std::printf("NG6: %s\n", ng6.error.c_str());
        return fail("NG6 n-gram table is missing or is not the required K6 EXL3 table");
    }
    std::printf("NG6: ngram_embedding.safetensors header=%llu B, K6=yes (rows=%llu, heads=%d, shards=%d)\n",
                (unsigned long long)ng6.header_bytes, (unsigned long long)ng6.rows,
                kExl3NgramHeads, ng6.shards);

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