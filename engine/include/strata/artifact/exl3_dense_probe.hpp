// include/strata/artifact/exl3_dense_probe.hpp - the dense / shared / head / indexer / MTP probe gate
// of the EXL3 manifest tool (EXL3-PORT-GUIDE.md §4 P1: "Fail closed on missing tensors or unknown
// formats").
//
// R01-5aa5e80da337e9fa#1 (canonical R01-fc7c3d3cb149c4e1#1): exl3_manifest printed the eight dense
// probes and then ignored every result.  probe_dense() returned false for a missing tensor - never
// inspected - and returned TRUE on a bit-rate mismatch, only appending "(rate!)" to the print, and
// the whole block had no handler for a tensor the accessor refuses.  The tool therefore went on to
// the NG6 probe, wrote the manifest and printed "EXL3 manifest: PASS" for a pack with a missing
// lm_head / mtp.fc_hidden / dense plane or a wrong dense rate (and aborted with 0xC0000409 when a
// trellis was present but a plane was not).  The engine's dense loader is fail-closed for a missing
// tensor, but no engine path checks an *expected* dense rate, so this tool is the only place a
// wrong-rate dense/MTP pack is caught.
//
// This header aggregates the same eight probes under the same print format and fails the pass if any
// required probe is missing, refused by the accessor, or carries a rate other than the declared
// integer K (a half-integer K = bits + 0.5 has frac == 1 and is printed as 4.5, never as 4).
//
// Header-only and templated on the accessor (has()/linear()), so the manifest tool and its CPU test
// link no extra object and the test can exercise the shipped code against a mock: a synthetic routed
// inventory would need 48*512*3 = 73,728 role groups (56.7 GiB).
#pragma once

#include <cstdio>
#include <exception>
#include <string>

#include "strata/artifact/exl3_model.hpp"

namespace strata {

/// One required dense/MTP probe: the tensor base and the Flash-Next pack's declared EXL3 bitrate.
/// These eight rates are the local pack spec (the tool already hard-codes the 2560/48/512/10/640
/// geometry); a pack with other dense rates must update this table.
struct Exl3DenseProbeSpec {
    const char* name;
    int bits;
};

inline constexpr int kExl3DenseProbeCount = 8;
inline const Exl3DenseProbeSpec kExl3DenseProbeSpecs[kExl3DenseProbeCount] = {
    {"model.language_model.layers.0.linear_attn.in_proj_qkv", 6},
    {"model.language_model.layers.0.linear_attn.out_proj", 6},
    {"model.language_model.layers.3.self_attn.q_proj", 6},
    {"model.language_model.layers.3.self_attn.indexer.index_qk_proj", 4},
    {"model.language_model.layers.0.mlp.shared_expert.gate_proj", 6},
    {"lm_head", 6},
    {"mtp.layers.0.mlp.experts.0.gate_proj", 4},
    {"mtp.fc_hidden", 5},
};

/// "6" for an integer K, "4.5" for K = bits + 0.5 (Exl3Linear.frac == 1).  Used by both the probe
/// line and the failure message so a half rate can never print as its integer part alone.
inline std::string exl3_rate_str(int bits, int frac) {
    return std::to_string(bits) + (frac != 0 ? "." + std::to_string(frac * 5) : "");
}

/// Run all eight required probes.  Prints the same per-probe line as before (plus the aggregate
/// result); returns false and sets `err` to the first offending "<name>: <reason>" when any probe is
/// missing, refused by linear(), or not at its declared integer rate.  Never throws for a probe.
template <class ModelT>
bool exl3_probe_dense_required(const ModelT& model, std::string& err) {
    err.clear();
    int bad = 0;
    std::printf("dense probes:\n");
    for (int i = 0; i < kExl3DenseProbeCount; ++i) {
        const Exl3DenseProbeSpec& p = kExl3DenseProbeSpecs[i];
        if (!model.has(p.name)) {
            std::printf("  dense MISSING %s\n", p.name);
            ++bad;
            if (err.empty()) err = std::string(p.name) + ": missing";
            continue;
        }
        Exl3Linear lin;
        try {
            lin = model.linear(p.name);
        } catch (const std::exception& e) {
            std::printf("  dense INVALID %s (%s)\n", p.name, e.what());
            ++bad;
            if (err.empty()) err = std::string(p.name) + ": " + e.what();
            continue;
        }
        const bool rate_ok = (lin.bits == p.bits && lin.frac == 0);
        const std::string rate = exl3_rate_str(lin.bits, lin.frac);
        std::printf("  dense %-58s in=%5d out=%6d K=%s cb=%d %s\n", p.name,
                    lin.in(), lin.out(), rate.c_str(), lin.cb, rate_ok ? "" : "(rate!)");
        if (!rate_ok) {
            ++bad;
            if (err.empty())
                err = std::string(p.name) + ": K=" + rate + ", want " + std::to_string(p.bits);
        }
    }
    if (bad != 0) {
        std::printf("dense probes: %d/%d REQUIRED probe(s) failed (%s)\n", bad, kExl3DenseProbeCount,
                    err.c_str());
        return false;
    }
    std::printf("dense probes: %d/%d ok\n", kExl3DenseProbeCount, kExl3DenseProbeCount);
    return true;
}

}  // namespace strata
