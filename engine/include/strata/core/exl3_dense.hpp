// include/strata/core/exl3_dense.hpp - build the engine WeightTable from an EXL3 safetensors model.
//
// The EXL3 dense loader (EXL3-PORT-GUIDE.md §4 P3 task 1): maps the HF tensor names to the engine's
// canonical roles, applies the converter's value transforms (Norm1, NegExp) and the GDN v-head
// permutation (Vr) LOSSLESSLY on the trellis + scales, uploads each EXL3 linear's trellis/suh/svh to
// the device and attaches a WeightRef::exl3 (Exl3Mat).  Non-EXL3 tensors (embeddings, norms, router,
// hyper-connections, conv, SSM params) are staged into a device arena in engine form.  No Q8_0
// requantization (the guide forbids silent requant; the fork's requant arm is a later opt-in A/B).
//
// PORTED from the Strata-EXL3 fork exl3_pack.cpp (MIT, 3069c310): role tables + Vr/Vt + stage_exl3.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace strata::core {
class WeightTable;
struct ModelGeometry;

class Exl3Dense {
public:
    Exl3Dense();
    ~Exl3Dense();
    Exl3Dense(const Exl3Dense&) = delete;
    Exl3Dense& operator=(const Exl3Dense&) = delete;
    /// Fill `wt` from the EXL3 model at `model_dir`.  With layer_hi >= 0 only trunk layers
    /// [layer_lo, layer_hi) are loaded (a layer split's stage); global/PLE tensors always.  The EXL3
    /// linears get WeightRef::exl3 (device Exl3Mat); the rest get device data in engine form.
    /// `load_embed` false skips token_embd (a later stage of a layer split never gathers rows: 1.27 GB of VRAM).
    bool build(const std::string& model_dir, WeightTable& wt, const ModelGeometry& g,
               std::string& err, int64_t layer_lo = 0, int64_t layer_hi = -1, bool load_embed = true);
    uint64_t exl3_bytes() const;    ///< device bytes of the uploaded EXL3 trellis/suh/svh
    uint64_t arena_bytes() const;   ///< device bytes of the staged non-EXL3 arena
    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::core