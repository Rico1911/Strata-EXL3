// include/strata/core/exl3_format.hpp - the EXL3 weight-format descriptor for the Strata engine.
//
// EXL3 (turboderp/ExLlamaV3) is NOT an S-form / GGML codebook block: a quantized linear is three
// planes -- trellis (I16 [in/16, out/16, 16*K]), suh (F16 [in]), svh (F16 [out]) -- plus a procedural
// codebook named by a `.mul1` / `.mcg` marker.  W = diag(suh) . H128 . W_hat . H128 . diag(svh).
// This header gives the engine an EXPLICIT format tag and per-role descriptors, rather than forcing
// EXL3 through the affine/IQ4NL S-form decoders (EXL3-PORT-GUIDE.md §2.A).
//
// The canonical routed-expert BLOB is the three roles' nine planes back to back, raw and lossless
// (no requantization).  Strata's existing ExpertLayout / FileExpertSource / ExpertCache own residency
// and bytes; this descriptor only tells the compute kernels where each role's planes sit inside a
// blob and how to decode them.  Offsets are relative to the blob base -- no global GPU pointers.
#pragma once

#include <cstdint>
#include <string>

namespace strata::core {

/// Format tag carried by a WeightRef / ExpertLayout to select the EXL3 dispatch BEFORE any plane
/// access.  Distinct from every GGML type id and from the S-form code_bits path.
inline constexpr int kExl3FormatTag = 0x45584C33;  // 'EXL3'

/// Codebook ids, as ExLlamaV3 numbers them (matches kernels::cpu::Exl3Codebook).
inline constexpr int kExl3Cb3Inst = 0, kExl3CbMcg = 1, kExl3CbMul1 = 2;

/// One quantized role (gate / up / down, or a dense projection) inside a blob or arena.
struct Exl3RoleDesc {
    uint64_t trellis_off = 0;   ///< byte offset of the trellis plane from the blob/region base
    uint64_t suh_off = 0;       ///< byte offset of suh (F16 [in])
    uint64_t svh_off = 0;       ///< byte offset of svh (F16 [out])
    int ki = 0, nj = 0;         ///< in/16, out/16
    int bits = 0;               ///< integer part of K
    int frac = 0;               ///< 0 or 1: K = bits + frac/2 (mul1 only)
    int cb = kExl3CbMul1;       ///< codebook id
    int in() const { return ki * 16; }
    int out() const { return nj * 16; }
    int words() const { return 16 * bits + 8 * frac; }   ///< uint16 words per 16x16 tile
    uint64_t trellis_bytes() const { return (uint64_t) ki * nj * words() * 2; }
    uint64_t suh_bytes() const { return (uint64_t) in() * 2; }
    uint64_t svh_bytes() const { return (uint64_t) out() * 2; }
    uint64_t bytes() const { return trellis_bytes() + suh_bytes() + svh_bytes(); }
};

/// One routed expert's canonical blob: gate, up, down back to back.  All offsets are from the blob
/// base.  For the Flash-Next EXL3 pack every routed expert shares this schema (K=4, H=2560, FF=640),
/// so the blob size is uniform; the descriptor is still per-layer so a variable-rate pack fits.
struct Exl3ExpertDesc {
    Exl3RoleDesc gate, up, down;
    uint64_t blob_bytes = 0;
    bool valid = false;
};

/// Build the canonical lossless blob layout for one expert from its role dimensions.  Planes are
/// laid out gate{trellis,suh,svh} | up{...} | down{...}, each plane 2-byte aligned (all are uint16).
/// `bits`/`cb` are shared by the three roles of a routed expert in this pack; a pack that differs per
/// role would set them per role before calling.  Returns false on a geometry the decoder cannot run.
inline bool exl3_expert_layout(int n_embd, int n_ff, int bits, int frac, int cb, Exl3ExpertDesc& d) {
    if (n_embd <= 0 || n_ff <= 0 || n_embd % 128 || n_ff % 128) return false;
    if (bits < 1 || bits > 8 || (frac != 0 && frac != 1) || (frac && cb != kExl3CbMul1)) return false;
    auto role = [&](int in, int out, Exl3RoleDesc& r) {
        r.ki = in / 16; r.nj = out / 16; r.bits = bits; r.frac = frac; r.cb = cb;
    };
    role(n_embd, n_ff, d.gate);   // gate: [H, FF]
    role(n_embd, n_ff, d.up);     // up:   [H, FF]
    role(n_ff, n_embd, d.down);   // down: [FF, H]
    uint64_t off = 0;
    auto place = [&](Exl3RoleDesc& r) {
        r.trellis_off = off; off += r.trellis_bytes();
        r.suh_off = off; off += r.suh_bytes();
        r.svh_off = off; off += r.svh_bytes();
    };
    place(d.gate); place(d.up); place(d.down);
    d.blob_bytes = off;
    d.valid = true;
    return true;
}

/// The Flash-Next routed-expert blob size (H=2560, FF=640, K=4, mul1): 2,476,800 B.  Computed, not
/// hard-coded, so a geometry change is caught by exl3_expert_layout rather than silently mis-indexed.
inline uint64_t exl3_flash_next_routed_blob_bytes() {
    Exl3ExpertDesc d;
    exl3_expert_layout(2560, 640, 4, 0, kExl3CbMul1, d);
    return d.blob_bytes;
}

}  // namespace strata::core