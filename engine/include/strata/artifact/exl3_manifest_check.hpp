// include/strata/artifact/exl3_manifest_check.hpp - the full routed-expert inventory check of the
// EXL3 manifest (EXL3-PORT-GUIDE.md §4 P1: verify tensor names, dimensions, dtype, codebook/mul1,
// shards and bounds; every one of the layer's 512 experts must share the same role schema).
//
// R01-6d19e79082e244dc#1: exl3_manifest validated only experts {0,1,255,511} per layer (576 of
// 48*512*3 = 73,728 role groups, 0.78 %) and then emitted ONE `routed_blob` layout and
// `routed_total` for all 512 experts.  The manifest is the only full-inventory metadata gate: the
// engine never reads the emitted file, and the production fetch path
// (Exl3BlobReader::copy_blob -> pread_plane) compares only each plane's stored byte length, not the
// trellis shape against the canonical descriptor.  A non-probed expert whose trellis has the
// canonical byte count but a different [in/16,out/16] (or whose `.mul1` marker is missing) therefore
// passes the sample, passes every pread length check, and is decoded with the canonical ki/nj and the
// wrong codebook.
//
// This header performs that coverage WITHOUT sampling, through the same Exl3Model accessor the
// loader uses: the tensors must resolve as an EXL3 linear (dtype/shape family, no bias, half-rate
// codebook), agree with the canonical in/out/bits/frac/cb, and carry exactly the canonical plane
// byte counts.  Header-only: the manifest tool and its CPU test link no extra object.
#pragma once

#include <cstdint>
#include <exception>
#include <string>

#include "strata/artifact/exl3_model.hpp"
#include "strata/core/exl3_format.hpp"

namespace strata {

/// One full-inventory pass.  `checked` counts the roles that matched; `expected` is
/// layers * experts * 3.  `error` is empty exactly when the pass returned true, and otherwise names
/// the first offending layer, expert and role.
struct Exl3InventoryAudit {
    long long checked = 0;
    long long expected = 0;
    std::string error;
};

/// Validate every routed expert role (gate/up/down) of every layer against `desc`.  Fails closed on
/// the first disagreement; never samples.  The message keeps the manifest's long-standing
/// "layer L expert E ROLE: ..." shape so a failing pack names the exact tensor group.
inline bool exl3_audit_routed_inventory(const Exl3Model& model, int layers, int experts,
                                        const core::Exl3ExpertDesc& desc, Exl3InventoryAudit& out) {
    static const char* const kRole[3] = {"gate_proj", "up_proj", "down_proj"};
    const core::Exl3RoleDesc* const want[3] = {&desc.gate, &desc.up, &desc.down};

    out = Exl3InventoryAudit{};
    if (layers <= 0 || experts <= 0) {
        out.error = "empty routed inventory";
        return false;
    }
    out.expected = (long long) layers * (long long) experts * 3;

    auto rate = [](int bits, int frac) {
        return std::to_string(bits) + (frac != 0 ? "." + std::to_string(frac * 5) : "");
    };

    for (int l = 0; l < layers; ++l) {
        const std::string layer = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
        for (int e = 0; e < experts; ++e) {
            const std::string pre = layer + std::to_string(e) + ".";
            for (int r = 0; r < 3; ++r) {
                const std::string base = pre + kRole[r];
                const core::Exl3RoleDesc& w = *want[r];
                std::string detail;

                Exl3Linear lin;
                try {
                    lin = model.linear(base);
                } catch (const std::exception& ex) {
                    detail = ex.what();
                }
                if (detail.empty() &&
                    (lin.in() != w.in() || lin.out() != w.out() || lin.bits != w.bits ||
                     lin.frac != w.frac || lin.cb != w.cb)) {
                    detail = "got in=" + std::to_string(lin.in()) + " out=" + std::to_string(lin.out()) +
                             " K=" + rate(lin.bits, lin.frac) + " cb=" + std::to_string(lin.cb) +
                             ", want in=" + std::to_string(w.in()) + " out=" + std::to_string(w.out()) +
                             " K=" + rate(w.bits, w.frac) + " cb=" + std::to_string(w.cb);
                }
                // The stored plane byte counts against the canonical descriptor (the same numbers the
                // production pread path compares; here against the canonical bytes, not each other).
                if (detail.empty()) {
                    const StTensor* tr = model.meta(base + ".trellis");
                    const StTensor* su = model.meta(base + ".suh");
                    const StTensor* sv = model.meta(base + ".svh");
                    if (tr == nullptr || su == nullptr || sv == nullptr) {
                        detail = "missing plane tensor";
                    } else if (tr->nbytes() != w.trellis_bytes() || su->nbytes() != w.suh_bytes() ||
                               sv->nbytes() != w.svh_bytes()) {
                        detail = "plane bytes mismatch (trellis/suh/svh " + std::to_string(tr->nbytes()) +
                                 "/" + std::to_string(su->nbytes()) + "/" + std::to_string(sv->nbytes()) +
                                 ", want " + std::to_string(w.trellis_bytes()) + "/" +
                                 std::to_string(w.suh_bytes()) + "/" + std::to_string(w.svh_bytes()) + ")";
                    }
                }
                if (!detail.empty()) {
                    out.error = "layer " + std::to_string(l) + " expert " + std::to_string(e) + " " +
                                kRole[r] + ": " + detail;
                    return false;
                }
                ++out.checked;
            }
        }
    }
    return true;
}

}  // namespace strata
