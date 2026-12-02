// tests/exl3_dense_probe_test.cpp - the EXL3 manifest's eight dense/shared/head/indexer/MTP probes
// are REQUIRED: a missing tensor, a tensor the accessor refuses, or a different declared rate must
// fail the manifest instead of being printed and ignored.
//
// Finding R01-5aa5e80da337e9fa#1 (canonical R01-fc7c3d3cb149c4e1#1): the pre-change block below is
// engine/src/artifact/exl3_manifest.cpp lines 100-116 at fa062d0d (verbatim).  probe_dense() returns
// false for a missing tensor and always returns true when a tensor resolves - a rate mismatch only
// appends "(rate!)" - and every call site discarded the result, so control reached "EXL3 manifest:
// PASS" for a pack with a missing lm_head / mtp.fc_hidden / dense plane or a wrong dense rate.  A
// trellis whose .suh is absent made linear() throw with no handler and killed the tool (Windows exit
// 3221226505 / 0xC0000409, no verdict); the control block reproduces that abort as an exception.
//
// The shipped exl3_probe_dense_required() is exercised against a mock accessor, because a synthetic
// routed inventory would need 48*512*3 = 73,728 role groups (56.7 GiB).  Each corrupt fixture changes
// exactly one property and the HEAD block must accept it (or throw), which is the discriminator: the
// fixed and legacy arms run over the same fixture in the same process.
#include "strata/artifact/exl3_dense_probe.hpp"

#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

using namespace strata;

namespace {

// Mock of the Exl3Model accessor surface the probe uses.  `present` is what linear() resolves;
// `broken` entries answer has() true but make linear() throw (a trellis without its .suh/.svh).
struct MockModel {
    std::map<std::string, Exl3Linear> present;
    std::set<std::string> broken;

    bool has(const std::string& base) const {
        return present.count(base) != 0 || broken.count(base) != 0;
    }
    Exl3Linear linear(const std::string& base) const {
        auto it = present.find(base);
        if (it == present.end()) throw std::runtime_error("exl3: no tensor " + base + ".suh");
        return it->second;
    }
};

Exl3Linear mk(int in, int out, int bits, int frac = 0) {
    Exl3Linear L;
    L.ki = in / 16;
    L.nj = out / 16;
    L.bits = bits;
    L.frac = frac;
    L.cb = 2;   // a half-integer K requires mul1, and Exl3Model::linear already enforces that
    return L;
}

MockModel make(const std::string& id) {
    MockModel m;
    m.present["model.language_model.layers.0.linear_attn.in_proj_qkv"] = mk(2560, 10240, 6);
    m.present["model.language_model.layers.0.linear_attn.out_proj"] = mk(6144, 2560, 6);
    m.present["model.language_model.layers.3.self_attn.q_proj"] = mk(2560, 12288, 6);
    m.present["model.language_model.layers.3.self_attn.indexer.index_qk_proj"] = mk(2560, 640, 4);
    m.present["model.language_model.layers.0.mlp.shared_expert.gate_proj"] = mk(2560, 640, 6);
    m.present["lm_head"] = mk(2560, 248320, 6);
    m.present["mtp.layers.0.mlp.experts.0.gate_proj"] = mk(2560, 640, 4);
    m.present["mtp.fc_hidden"] = mk(2560, 2560, 5);

    if (id == "missing_lm_head") {
        m.present.erase("lm_head");
    } else if (id == "missing_mtp_fc") {
        m.present.erase("mtp.fc_hidden");
    } else if (id == "indexer_k6") {
        m.present["model.language_model.layers.3.self_attn.indexer.index_qk_proj"] = mk(2560, 640, 6);
    } else if (id == "shared_k5") {
        m.present["model.language_model.layers.0.mlp.shared_expert.gate_proj"] = mk(2560, 640, 5);
    } else if (id == "mtp_expert_k6") {
        m.present["mtp.layers.0.mlp.experts.0.gate_proj"] = mk(2560, 640, 6);
    } else if (id == "indexer_k45") {
        // K = 4.5: bits == the declared 4, so the HEAD print gate and its "(rate!)" check are blind.
        m.present["model.language_model.layers.3.self_attn.indexer.index_qk_proj"] = mk(2560, 640, 4, 1);
    } else if (id == "trellis_only_qkv") {
        m.present.erase("model.language_model.layers.0.linear_attn.in_proj_qkv");
        m.broken.insert("model.language_model.layers.0.linear_attn.in_proj_qkv");
    } else if (id != "complete") {
        throw std::runtime_error("unknown case " + id);
    }
    return m;
}

// The pre-change dense-probe block of engine/src/artifact/exl3_manifest.cpp, verbatim (lines 100-116
// at fa062d0d794971664f62510fd9f640e27909b924).  The trailing `return true` is the control flow that
// followed it: no probe result was aggregated, so reaching the closing brace is reaching
// "EXL3 manifest: PASS".  Returns true = control still reaches PASS; throws where the real tool
// aborted on the uncaught exception (trellis-only fixture).
bool legacy_probe_block(const MockModel& model) {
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
    return true;   // HEAD: no probe result is aggregated
}

int g_fails = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fails;
}

struct Case {
    const char* id;
    const char* label;
    const char* must_name;    // the shipped failure must name the tensor
    const char* must_reason;  // ...and the cause: "missing", "no tensor", or the rate text
    bool legacy_throws;       // HEAD aborts instead of reaching PASS (the 0xC0000409 class)
};

const Case kCases[] = {
    {"complete", "complete inventory", "", "", false},
    {"missing_lm_head", "missing lm_head", "lm_head", "missing", false},
    {"missing_mtp_fc", "missing mtp.fc_hidden", "mtp.fc_hidden", "missing", false},
    {"indexer_k6", "indexer at K=6 (declared 4)",
     "model.language_model.layers.3.self_attn.indexer.index_qk_proj", "K=6, want 4", false},
    {"shared_k5", "shared_expert at K=5 (declared 6)",
     "model.language_model.layers.0.mlp.shared_expert.gate_proj", "K=5, want 6", false},
    {"mtp_expert_k6", "MTP expert gate at K=6 (declared 4)",
     "mtp.layers.0.mlp.experts.0.gate_proj", "K=6, want 4", false},
    {"indexer_k45", "indexer at K=4.5 (declared 4, bits equal)",
     "model.language_model.layers.3.self_attn.indexer.index_qk_proj", "K=4.5, want 4", false},
    {"trellis_only_qkv", "trellis present without suh/svh (qkv)",
     "model.language_model.layers.0.linear_attn.in_proj_qkv", "no tensor", true},
};

}  // namespace

int main() {
    check(kExl3DenseProbeCount == 8, "the required probe table has eight entries");

    for (const Case& c : kCases) {
        std::printf("\n-- %s\n", c.label);
        const MockModel model = make(c.id);
        const bool complete = std::string(c.id) == "complete";

        // HEAD control: must ACCEPT every deficient fixture (except the trellis-only one, where the
        // real tool died on the uncaught exception this block raises).
        bool legacy_accepts = false;
        bool legacy_threw = false;
        try {
            legacy_accepts = legacy_probe_block(model);
        } catch (const std::exception& e) {
            legacy_threw = true;
            std::printf("  legacy: uncaught exception (%s) = the tool's abort\n", e.what());
        }
        if (c.legacy_throws) {
            check(legacy_threw, std::string(c.label) + ": HEAD control throws (the measured abort)");
        } else {
            check(!legacy_threw && legacy_accepts,
                  std::string(c.label) + ": HEAD control reaches PASS (probe result discarded)");
        }

        // The shipped gate over the identical fixture.
        std::string err;
        const bool ok = exl3_probe_dense_required(model, err);
        if (complete) {
            check(ok, std::string(c.label) + ": shipped probe ACCEPTS");
            check(err.empty(), std::string(c.label) + ": no error recorded");
        } else {
            check(!ok, std::string(c.label) + ": shipped probe REJECTS");
            check(!ok && err.find(c.must_name) != std::string::npos,
                  std::string(c.label) + ": error names '" + c.must_name + "' (" + err + ")");
            check(!ok && err.find(c.must_reason) != std::string::npos,
                  std::string(c.label) + ": error states '" + c.must_reason + "'");
            check(err.rfind(c.must_name, 0) == 0,
                  std::string(c.label) + ": the first offending tensor is reported");
        }
    }

    std::printf("\nEXL3 manifest dense/MTP gate: %s (%d failed checks)\n", g_fails ? "FAIL" : "PASS",
                g_fails);
    return g_fails ? 1 : 0;
}
