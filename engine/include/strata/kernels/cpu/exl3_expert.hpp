// include/strata/kernels/cpu/exl3_expert.hpp - the EXL3 routed-expert compute adapter for Strata's
// existing CPU expert pool.  Reads one expert's canonical lossless blob (core/exl3_format.hpp) and
// produces the UNWEIGHTED FFN output rows the pool's combine expects (router weights applied once by
// moe_combine, exactly like the GGUF native rows).  No separate engine / cache: this is the kernel
// behind the existing ExpertSource -> ExpertPool seam (EXL3-PORT-GUIDE.md §2.B/D).
//
// The arithmetic is the verified scalar codec (kernels/cpu/exl3.hpp): gate/up/down each decoded with
// the Hadamard folded into the activation (exl3_folded_gemv), h = silu(gate) * up, down on h.  This is
// the correctness path; the AVX2/AVX-512 and RDNA4 kernels replace the inner decode later at parity.
#pragma once

#include "strata/core/exl3_format.hpp"

#include <cstdint>

namespace strata::kernels::cpu {

/// One expert's full FFN: out[t*H + j] = down_j . (silu(gate . x[t]) * (up . x[t])), unweighted.
/// `x` is (nt, H) fp32, `out` (nt, H) fp32.  `blob` holds the canonical gate|up|down planes.
/// Returns false on an invalid descriptor.  H = d.gate.in(), FF = d.gate.out().
bool exl3_expert_ffn(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob,
                     const float* x, int nt, float* out);

/// The materializing reference path (exl3_folded_gemv per role) - what exl3_expert_ffn ran before the fused CPU
/// path, and what it still runs under STRATA_EXL3_CPU_REF=1.  For parity tests.
bool exl3_expert_ffn_reference(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob,
                               const float* x, int nt, float* out);

/// The fused FFN split for the pool's threads, in two phases on 128-channel blocks (the Hadamard block size, so the
/// arithmetic is the whole-expert call's): exl3_gu_block writes h[128 b .. 128 b + 128) (fp16-rounded silu(g) * u) of
/// one row; once every block of h is there, exl3_down_block writes out[128 b .. 128 b + 128).  `h` holds FF floats.
bool exl3_gu_block(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* x, int b, float* h);
bool exl3_down_block(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* h, int b, float* out);
// the same FFN split finer for the CPU pool: one role's (0 gate, 1 up) 128-column block (after H and svh) into raw[],
// then a down block from both roles' raw rows (silu and the f16 rounding inside); bit-identical to the pair above
bool exl3_role_block(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* x, int role, int b, float* raw);
bool exl3_down_block_gu(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* g, const float* u, int b,
                        float* out);
// the same for m <= 4 rows that share the expert: one decode, each row's values as the single-row calls'
bool exl3_role_block_rows(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* const* x, int m, int role, int b,
                          float* const* raw);
bool exl3_down_block_gu_rows(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob, const float* const* g,
                             const float* const* u, int m, int b, float* const* out);

/// gate/up rows [r0, r1) of the intermediate: ff[t*FF + r] = silu(gate_r . x[t]) * (up_r . x[t]).
/// `x` (nt, H) fp32, `ff` (nt, FF) fp32 (rows outside [r0,r1) untouched).  Pool row-split seam.
bool exl3_gu_rows(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob,
                  const float* x, int nt, float* ff, int r0, int r1);

/// down rows [r0, r1): out[t*H + r] = down_r . h[t], `h` (nt, FF) fp32, `out` (nt, H) fp32.
bool exl3_down_rows(const strata::core::Exl3ExpertDesc& d, const uint8_t* blob,
                    const float* h, int nt, float* out, int r0, int r1);

}  // namespace strata::kernels::cpu