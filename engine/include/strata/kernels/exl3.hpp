// include/strata/kernels/exl3.hpp - GPU EXL3 weight-format kernels for the Strata engine.
//
// EXL3 (turboderp/ExLlamaV3) reconstructs W = diag(suh) . H128 . W_hat . H128 . diag(svh) from a packed
// trellis.  These are the GPU entries the existing dense (gemv_quantized) and expert (pool/verify)
// dispatches call for an EXL3 tensor.  The decode math is the verified scalar codec's twin
// (src/kernels/cpu/exl3.cpp), checked bit-for-bit on gfx1201 (tests/exl3_gpu_parity, rel 6.6e-7).
//
// PORTED for the Strata PR20 EXL3 port; Exl3Mat ABI from the Strata-EXL3 fork (MIT, 3069c310).  This is
// the correctness path (decode + Hadamard + matmul); RDNA4 WMMA optimization replaces the inner loop
// later at parity (EXL3-PORT-GUIDE.md §4 P2/P5).  No separate engine/cache: kernels behind Strata seams.
#pragma once

#include <cstdint>
#include <cstddef>

#include "strata/core/exl3_format.hpp"

namespace strata::kernels {

// Physical trellis layout (Native = safetensors order).  Kept for ABI parity with the fork.
enum class Exl3TrellisLayout : uint32_t { Native = 0, Band8 = 1 };

// One quantized EXL3 matrix on the DEVICE.  trellis [ki,nj,16*K] uint16, suh [ki*16] fp16,
// svh [nj*16] fp16.  cb 0=3inst 1=mcg 2=mul1.  48-byte ABI (layout in the tail padding).
struct Exl3Mat {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0, cb = 2;
    int frac = 0;
    Exl3TrellisLayout layout = Exl3TrellisLayout::Native;
    int words() const { return 16 * bits + 8 * frac; }
    int in() const { return ki * 16; }
    int out() const { return nj * 16; }
};
static_assert(sizeof(void*) != 8 || sizeof(Exl3Mat) == 48, "Exl3Mat must keep its 48-byte ABI");

// One routed expert's three device matrices.
struct Exl3Group { Exl3Mat gate, up, down; int first = 0, rows = 0; };

// Scratch for the decode-time GEMV/FFN, owned by one ordered execution context (a session stream).
// Reserve BEFORE graph capture (a lazy cudaMalloc inside a capture is fatal); the buffers grow to the
// largest shape reserved.  Distinct concurrent streams/devices use distinct workspaces.
class Exl3Workspace {
public:
    Exl3Workspace();
    ~Exl3Workspace();
    Exl3Workspace(const Exl3Workspace&) = delete;
    Exl3Workspace& operator=(const Exl3Workspace&) = delete;
    // Reserve room for a k x n matrix GEMV (W_hat k*n fp16, xh k f32, y n f32) and an FFN of hidden H,
    // intermediate FF (gate/up/down).  Idempotent / grows.  Returns false on OOM.
    bool reserve(int k, int n, int H, int FF, int tokens);
    void* what() const { return what_; }   // k*n fp16
    void* xh() const { return xh_; }       // tokens*k f32
    void* y() const { return y_; }         // tokens*n f32
    void* h() const { return h_; }         // tokens*FF f32 (FFN intermediate)
    void* x16() const { return x16_; }     // tokens*k fp16
    void* h16() const { return h16_; }     // tokens*FF fp16
    // fused-path scratch: xh (max in), z (max out) and the expert-FFN scratch
    bool reserve_fused(int max_in, int max_out, uint64_t ffn_bytes);
    float* fxh() const { return (float*) fxh_; }
    float* fz() const { return (float*) fz_; }
    void* ffn() const { return ffn_; }
    size_t fxh_cap() const { return fxh_cap_ / 4; }
    size_t fz_cap() const { return fz_cap_ / 4; }
    size_t ffn_cap() const { return ffn_cap_; }
private:
    void* fxh_ = nullptr; size_t fxh_cap_ = 0;
    void* fz_ = nullptr; size_t fz_cap_ = 0;
    void* ffn_ = nullptr; size_t ffn_cap_ = 0;
    void* what_ = nullptr; size_t what_cap_ = 0;
    void* xh_ = nullptr; size_t xh_cap_ = 0;
    void* y_ = nullptr; size_t y_cap_ = 0;
    void* h_ = nullptr; size_t h_cap_ = 0;
    void* x16_ = nullptr; size_t x16_cap_ = 0;
    void* h16_ = nullptr; size_t h16_cap_ = 0;
};

// Dense GEMV for the engine's f32 activation: y = H(x . suh) @ W_hat . H . svh (one token).
// x [ki*16] f32, y [nj*16] f32.  `ws` supplies scratch (reserved).  stream may be null.
// This is the entry gemv_quantized uses for an EXL3 dense linear.
void exl3_gemv_f32(const float* x, const Exl3Mat& m, float* y, Exl3Workspace& ws, void* stream);

// One routed expert's unweighted FFN on the GPU: out[t*H+j] = down_j . (silu(gate.x[t]) * (up.x[t])).
// x [tokens*H] f32, out [tokens*H] f32.  Router weights applied once by the caller's combine.
void exl3_expert_ffn_gpu(const Exl3Group& g, const float* x, int tokens, float* out,
                         Exl3Workspace& ws, void* stream);

// Reconstruct W (original basis, fp16) on the GPU: out [ki*16 x nj*16].  stream may be null.
void exl3_reconstruct_weight(const Exl3Mat& m, uint16_t* out, void* stream);

// Global per-device workspace for the dense GEMV dispatch (gemv_quantized).  MUST be reserved
// (exl3_reserve) before any graph capture that calls exl3_gemv_f32; a lazy cudaMalloc inside a
// capture is fatal.  The dense loader reserves the largest projection shape at load time.
Exl3Workspace& exl3_workspace(int device);
bool exl3_reserve(int device, int k, int n, int H, int FF, int tokens);

// ---- fused trellis decode-GEMV (src/kernels/cuda/exl3_fused.cu): W_hat is decoded per 16x16 tile in
// registers, never materialized.  Same rounding boundaries as the CPU codec / CPU expert FFN; results
// differ from them only by f32 summation order.  Integer bitrates 2..8, any codebook, in/out % 128.
bool exl3_fused_supported(const Exl3Mat& m);
// One-token dense GEMV.  xh_scratch >= m.in() floats, z_scratch >= m.out() floats (device).
void exl3_gemv_fused_f32(const float* x, const Exl3Mat& m, float* y, float* xh_scratch, float* z_scratch,
                         void* stream);
// Device scratch bytes for `routes` routed-expert FFNs (exl3_moe_rows_* / exl3_ffn_mats_fused).
uint64_t exl3_moe_scratch_bytes(const core::Exl3ExpertDesc& d, int routes);
// Routed-expert FFN from canonical blobs.  Route r (r < routes, and r < *d_n when d_n is given):
// blob d_blobs[r] (null -> route skipped, output row untouched), input row x[(d_tok ? d_tok[r] : r) * x_row],
// UNWEIGHTED output row out[(d_dst ? d_dst[r] : r) * out_row].  All tables are DEVICE memory; nothing here
// synchronizes or allocates, so it may be captured.  Returns false (nothing launched) on a descriptor
// the fused path cannot run.
bool exl3_moe_rows_blobs(const uint8_t* const* d_blobs, const core::Exl3ExpertDesc& d, int routes,
                         const int* d_n, const float* x, long x_row, const int32_t* d_tok,
                         const int32_t* d_dst, float* out, long out_row, void* scratch, void* stream);
// The same with blobs addressed as cache_base + d_slot[r] * slot_stride (d_slot[r] < 0 -> skipped).
// The blob table is built inside `scratch` (exl3_moe_scratch_bytes covers it).
bool exl3_moe_rows_slots(const uint8_t* cache_base, uint64_t slot_stride, const int32_t* d_slot, int routes,
                         const int* d_n, const core::Exl3ExpertDesc& d, const float* x, long x_row,
                         const int32_t* d_tok, const int32_t* d_dst, float* out, long out_row, void* scratch,
                         void* stream);
// One expert given as three device matrices (the shared expert): out[t] = down(silu(gate x[t]) * up x[t]).
bool exl3_ffn_mats_fused(const Exl3Group& g, const float* x, int tokens, float* out, void* scratch, void* stream);
// `rows` independent rows (verify windows): y[r * y_row] = W x[r * x_row].  Scratch: rows*in and rows*out floats.
void exl3_gemv_fused_rows_f32(const float* x, long x_row, int rows, const Exl3Mat& m, float* y, long y_row,
                              float* xh_scratch, float* z_scratch, void* stream);
// The verify window's grouped plan (moe_grouped_s2's contract): group g < *n_groups (device) has blob grp_ptr[g] and
// entries [grp_start[g], grp_start[g+1]); entry e reads x row ent_tok[e] and writes the UNWEIGHTED out row ent_dst[e].
// Capacity-sized, device tables only (capture-safe).  scratch >= exl3_moe_grouped_scratch_bytes(d, cap_entries).
uint64_t exl3_moe_grouped_scratch_bytes(const core::Exl3ExpertDesc& d, int cap_entries);
bool exl3_moe_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                      const int32_t* ent_dst, const int32_t* ent_tok, int cap_entries, const core::Exl3ExpertDesc& d,
                      const float* x, long x_row, float* out, long out_row, void* scratch, void* stream,
                      int max_rows = 0);   // 1..8: the most entries one group holds -> one GEMV per group (else per entry)
// Full reconstruction for the prompt GEMMs: out[(j - out0) * out_stride + i] = fp16(W[i][j]) for output channels
// j in [out0, out0 + out_rows) (multiples of 128), every input i - the weight in [out][in] form.  False (nothing
// launched) on a shape it cannot take.  W = diag(suh) H128 W_hat H128 diag(svh), f32 inside, one rounding.
bool exl3_reconstruct_f16(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh, int ki, int nj, int bits,
                          int cb, int frac, int out0, int out_rows, uint16_t* out, long out_stride, void* stream);
// One routed expert from its canonical blob: gu = gate/up INTERLEAVED [2*FF][H] (row 2f gate f, 2f+1 up f), down
// [H][FF] - the prefill expert GEMMs' dq_gu / dq_d layout.
// The prompt path's routed experts without a rebuilt W (gfx12 WMMA on the trellis decoded in registers, rotations on
// the activation side).  One group of up to exl3_prefill_group_max() entries: entry i is expert blob blobs[i] over the gathered rows
// [o[i], o[i] + nr[i]) of xs (fp16, H per row); y gets those rows' FFN outputs (f32, H per row).  xr is scratch of
// 2*H fp16 per row (it may be y's buffer: read before y is written), hr FF fp16 per row.  K4 mul1 experts only.
bool exl3_prefill_fused_supported(const core::Exl3ExpertDesc& d);
int exl3_prefill_group_max();
// y[r] = the matrix applied to x[r] for many rows on WMMA (the prompt path's form of exl3_gemv_fused_rows_f32): x f32
// rows (x_row apart), y f32 rows (y_row apart), xr scratch of rows * in() fp16.  K4 mul1 native-layout matrices, gfx12;
// false (nothing launched) otherwise.
bool exl3_dense_wmma_supported(const Exl3Mat& m);
bool exl3_dense_wmma_f32(const float* x, long x_row, int rows, const Exl3Mat& m, float* y, long y_row, uint16_t* xr,
                         void* stream);   // entries a group may hold (64)
bool exl3_moe_prefill_group(const uint8_t* const* blobs, const int* o, const int* nr, int n, const core::Exl3ExpertDesc& d,
                            const uint16_t* xs, uint16_t* xr, uint16_t* hr, float* y, void* stream,
                            const int32_t* row_tok = nullptr);   // row_tok: row r reads xs row row_tok[r]
bool exl3_reconstruct_expert_f16(const uint8_t* blob, const core::Exl3ExpertDesc& d, uint16_t* gu, uint16_t* down,
                                 void* stream);
// BF16 embedding rows for `tokens` device token ids: out[t][0..n) = table[tok[t]][0..n) as f32 (exact).
void exl3_embed_bf16_gather(const uint16_t* table, const int32_t* d_tok, int tokens, int n, float* out, void* stream);
// Test hook: the fused kernels' decode of all 65536 windows of codebook `cb` (fp16 bits in the low half of each
// of 65536 uint32 at out_dev) - compared bit for bit against the CPU codebook LUT by tests/exl3_fused_parity.
void exl3_fused_codebook(int cb, uint32_t* out_dev, void* stream);
// STRATA_EXL3_REF_GEMV=1 keeps the materializing correctness path (A/B and parity arm).
bool exl3_ref_gemv();

// Gather one BF16 embedding row to f32 (the EXL3 model ships token_embd as BF16, not an S-form).
// row [n] bf16 device, out [n] f32 device.  Exact (bf16 is the top half of f32).
void exl3_embed_bf16_row(const uint16_t* row, float* out, int n, void* stream);

}  // namespace strata::kernels