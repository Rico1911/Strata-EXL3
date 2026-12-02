// src/core/exl3_dense.cpp - build the engine WeightTable from an EXL3 safetensors model (lossless).
//
// PORTED from the Strata-EXL3 fork exl3_pack.cpp (MIT, 3069c310): the role tables, the converter's
// value transforms (Norm1/NegExp) and the GDN v-head permutation (Vr), and the lossless stage_exl3
// trellis upload.  The fork's default Q8_0 dense requantization is deliberately NOT ported
// (EXL3-PORT-GUIDE.md §1.4: no silent requantization; a later opt-in A/B arm).  EXL3 linears keep
// their trellis and are served by the EXL3 GPU GEMV (kernels/exl3.hpp).
#include "strata/core/exl3_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/artifact/exl3_model.hpp"
#include "strata/artifact/safetensors.hpp"
#include "strata/kernels/exl3.hpp"
#include "strata/kernels/cpu/exl3.hpp"

#if defined(STRATA_USE_HIP)
#include "strata/hip_compat/cuda_runtime.h"
#else
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core {
namespace {

enum class Form { F32, BF16, F16 };
enum class Xf { Id, Swap, Conv1d, SplitQ, SplitK };
enum class Vr { None, Out, OutV, In, Conv };
enum class Vt { None, Norm1, NegExp };

struct RoleSpec {
    const char* engine; const char* hf;
    bool exl3; bool qsa_only; bool gdn_only;
    Form form; Xf xf; bool global;
    bool deq = false; Vr vr = Vr::None; Vt vt = Vt::None;
};

int64_t v_src_head(int64_t t, int64_t n_k, int64_t v_per_k) { return (t % n_k) * v_per_k + t / n_k; }
template <typename T>
void reorder_v_blocks(T* p, int64_t off, int64_t n_v, int64_t block, int64_t n_k, int64_t v_per_k) {
    std::vector<T> tmp(p + off, p + off + n_v * block);
    for (int64_t t = 0; t < n_v; ++t)
        std::memcpy(p + off + t * block, tmp.data() + v_src_head(t, n_k, v_per_k) * block, block * sizeof(T));
}

const RoleSpec kCommon[] = {
    {"hc_attn_down.weight", "attn_hyper_connection.input_mix_weight_down.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"hc_attn_inject.weight", "attn_hyper_connection.block_inject_weight.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"hc_ffn_down.weight", "mlp_hyper_connection.input_mix_weight_down.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"hc_ffn_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"ffn_gate_inp.weight", "mlp.gate.weight", false, false, false, Form::BF16, Xf::Swap, false},
    {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj", true, false, false, Form::F16, Xf::Id, false},
    {"ffn_up_shexp.weight", "mlp.shared_expert.up_proj", true, false, false, Form::F16, Xf::Id, false},
    {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj", true, false, false, Form::F16, Xf::Id, false},
    {"hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", false, false, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
    {"hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", false, false, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
    {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", false, false, false, Form::BF16, Xf::Id, false},
};
const RoleSpec kGdn[] = {
    {"attn_qkv.weight", "linear_attn.in_proj_qkv", true, false, true, Form::F16, Xf::Id, false, false, Vr::OutV},
    {"attn_gate.weight", "linear_attn.in_proj_z", true, false, true, Form::F16, Xf::Id, false, false, Vr::Out},
    {"ssm_out.weight", "linear_attn.out_proj", true, false, true, Form::F16, Xf::Id, false, false, Vr::In},
    {"ssm_conv1d.weight", "linear_attn.conv1d.weight", false, false, true, Form::F32, Xf::Conv1d, false, false, Vr::Conv},
    {"ssm_alpha.weight", "linear_attn.in_proj_a.weight", false, false, true, Form::BF16, Xf::Swap, false, false, Vr::Out},
    {"ssm_beta.weight", "linear_attn.in_proj_b.weight", false, false, true, Form::BF16, Xf::Swap, false, false, Vr::Out},
    {"ssm_a", "linear_attn.A_log", false, false, true, Form::F32, Xf::Id, false, false, Vr::Out, Vt::NegExp},
    {"ssm_dt.bias", "linear_attn.dt_bias", false, false, true, Form::F32, Xf::Id, false, false, Vr::Out},
    {"ssm_norm.weight", "linear_attn.norm.weight", false, false, true, Form::F32, Xf::Id, false},
};
const RoleSpec kQsa[] = {
    {"attn_q.weight", "self_attn.q_proj", true, true, false, Form::F16, Xf::Id, false},
    {"attn_k.weight", "self_attn.k_proj", true, true, false, Form::F16, Xf::Id, false},
    {"attn_v.weight", "self_attn.v_proj", true, true, false, Form::F16, Xf::Id, false},
    {"attn_output.weight", "self_attn.o_proj", true, true, false, Form::F16, Xf::Id, false},
    {"attn_q_norm.weight", "self_attn.q_norm.weight", false, true, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
    {"attn_k_norm.weight", "self_attn.k_norm.weight", false, true, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
    {"indexer.q_proj.weight", "self_attn.indexer.index_qk_proj", false, true, false, Form::BF16, Xf::SplitQ, false, true},
    {"indexer.k_proj.weight", "self_attn.indexer.index_qk_proj", false, true, false, Form::BF16, Xf::SplitK, false, true},
    {"indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight", false, true, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
    {"indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight", false, true, false, Form::F32, Xf::Id, false, false, Vr::None, Vt::Norm1},
};
const RoleSpec kGlobal[] = {
    {"token_embd.weight", "model.language_model.embed_tokens.weight", false, false, false, Form::BF16, Xf::Swap, true},
    {"output.weight", "lm_head", true, false, false, Form::F16, Xf::Id, true},
    {"output_hc_norm.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight", false, false, false, Form::F32, Xf::Id, true, false, Vr::None, Vt::Norm1},
    {"output_hc_down.weight", "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", false, false, false, Form::BF16, Xf::Swap, true},
    {"output_hc_up.weight", "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", false, false, false, Form::BF16, Xf::Swap, true},
};
const RoleSpec kPle[] = {
    {"blk.1.ple_key.weight", "model.language_model.layers.1.ple.key_proj.weight", false, false, false, Form::BF16, Xf::Swap, true},
    {"blk.1.ple_value.weight", "model.language_model.layers.1.ple.value_proj.weight", false, false, false, Form::BF16, Xf::Swap, true},
    {"blk.1.ple_norm_key.weight", "model.language_model.layers.1.ple.norm_key.weight", false, false, false, Form::F32, Xf::Id, true, false, Vr::None, Vt::Norm1},
    {"blk.1.ple_norm_query.weight", "model.language_model.layers.1.ple.norm_query.weight", false, false, false, Form::F32, Xf::Id, true, false, Vr::None, Vt::Norm1},
    {"blk.1.ple_norm_conv.weight", "model.language_model.layers.1.ple.norm_conv.weight", false, false, false, Form::F32, Xf::Id, true, false, Vr::None, Vt::Norm1},
    {"blk.1.ple_conv1d.weight", "model.language_model.layers.1.ple.conv1d.weight", false, false, false, Form::F16, Xf::Conv1d, true},
};
const char* kLayerPrefix = "model.language_model.layers.";

float bf16_to_f32(uint16_t h) { uint32_t f = (uint32_t)h << 16; float o; std::memcpy(&o, &f, 4); return o; }
float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1F, man = h & 0x3FF, f;
    if (exp == 0) { if (!man) f = sign; else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; --exp; } man &= 0x3FF; f = sign | (exp << 23) | (man << 13); } }
    else if (exp == 0x1F) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float o; std::memcpy(&o, &f, 4); return o;
}
uint16_t f32_to_bf16(float v) { uint32_t f; std::memcpy(&f, &v, 4); return (uint16_t)(((f + 0x8000u) & 0xFFFF0000u) >> 16); }
uint16_t f32_to_f16(float v) {
    uint32_t f; std::memcpy(&f, &v, 4); uint32_t sign = (f >> 16) & 0x8000u, m = f & 0x7FFFFFu;
    int e = (int)((f >> 23) & 0xFF) - 127 + 15;
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) { if (e < -10) return (uint16_t)sign; m |= 0x800000u; uint32_t s = (uint32_t)(14 - e), h = m >> s, rem = m & ((1u << s) - 1), half = 1u << (s - 1); if (rem > half || (rem == half && (h & 1))) ++h; return (uint16_t)(sign | h); }
    uint32_t h = m >> 13, rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) { ++h; if (h == 0x400u) { h = 0; ++e; } }
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)e << 10) | h);
}

}  // namespace

struct Exl3Dense::Impl {
    std::string dir;
    Exl3Model model;
    std::vector<void*> dev_allocs;
    int device = -1;
    uint64_t exl3_bytes = 0, arena_bytes = 0;
    // The two deq roles of one QSA layer (indexer.q_proj.weight and indexer.k_proj.weight) are
    // column slices of the SAME trellis and together cover all of its output columns, so the full
    // weight is reconstructed once per tensor and both roles slice it.  Rebuilding it per role did
    // exactly twice the reconstruct work (measured 2.0x on the deq load step, see EXL3-PORT-STATUS.md).
    std::string deq_key;
    std::vector<uint16_t> deq_w;

    explicit Impl(const std::string& d) : dir(d), model(d) {
        if (cudaGetDevice(&device) != cudaSuccess) throw std::runtime_error("exl3: no CUDA device");
    }
    ~Impl() {
        int prev = -1; (void)cudaGetDevice(&prev); (void)cudaSetDevice(device);
        for (void* p : dev_allocs) (void)cudaFree(p);
        if (prev >= 0) (void)cudaSetDevice(prev);
    }
    void* alloc(size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes ? bytes : 1) != cudaSuccess) throw std::runtime_error("exl3: cudaMalloc failed");
        dev_allocs.push_back(p); return p;
    }
    // The reconstructed original-basis weight of one deq tensor (fp16, [in][out] row-major), built
    // on the first role that needs it and reused by the next: the two roles are staged back to back.
    const std::vector<uint16_t>& deq_full(const std::string& hf, const Exl3Linear& L) {
        const size_t n = (size_t)L.in() * L.out();
        if (deq_key != hf || deq_w.size() != n) {
            deq_w.assign(n, 0);
            strata::kernels::cpu::exl3_reconstruct_weight(L.trellis, L.ki, L.nj, L.bits,
                (strata::kernels::cpu::Exl3Codebook)L.cb, L.suh, L.svh, deq_w.data());
            deq_key = hf;
        }
        return deq_w;
    }
    // load-time only: do not keep the last reconstructed deq tensor alive for the inference lifetime
    void release_deq_cache() { deq_key.clear(); std::vector<uint16_t>().swap(deq_w); }
    const StTensor* raw(const std::string& name) { return model.meta(name); }
    void read_f32(const std::string& name, std::vector<float>& out) {
        const StTensor* t = model.meta(name);
        if (!t) throw std::runtime_error("exl3: no tensor " + name);
        const uint8_t* p = model.tensor_data(name);
        if (!p) throw std::runtime_error("exl3: no data " + name);
        const size_t n = t->nelem(); out.resize(n);
        if (t->dtype == "F32") std::memcpy(out.data(), p, n * 4);
        else if (t->dtype == "F16" || t->dtype == "BF16") {
            const uint16_t* h = (const uint16_t*)p; const bool bf = t->dtype == "BF16";
            for (size_t i = 0; i < n; ++i) out[i] = bf ? bf16_to_f32(h[i]) : f16_to_f32(h[i]);
        } else throw std::runtime_error("exl3: unsupported dtype " + t->dtype + " for " + name);
    }
};

Exl3Dense::Exl3Dense() : impl_(nullptr) {}
Exl3Dense::~Exl3Dense() = default;
uint64_t Exl3Dense::exl3_bytes() const { return impl_ ? impl_->exl3_bytes : 0; }
uint64_t Exl3Dense::arena_bytes() const { return impl_ ? impl_->arena_bytes : 0; }

namespace {

bool stage_role(Exl3Dense::Impl& im, const RoleSpec& r, const ModelGeometry& g, const std::string& hf,
                const std::string& eng, uint8_t*& dst, WeightRef& out, std::string& err) {
    if (r.deq) {
        Exl3Linear L = im.model.linear(hf);
        // one reconstruct per deq tensor: both indexer roles are slices of this one weight (see Impl::deq_full)
        const std::vector<uint16_t>& w = im.deq_full(hf, L);
        const bool q = r.xf == Xf::SplitQ;
        const int oc = q ? L.out() * 4 / 5 : L.out() / 5, c0 = q ? 0 : oc * 4;
        std::vector<float> engf((size_t)L.in() * oc);
        for (int i = 0; i < L.in(); ++i)
            for (int j = 0; j < oc; ++j) engf[(size_t)j * L.in() + i] = f16_to_f32(w[(size_t)i * L.out() + c0 + j]);
        const int64_t elems = (int64_t)engf.size(); const size_t bytes = (size_t)elems * 2;
        for (int64_t i = 0; i < elems; ++i) ((uint16_t*)dst)[i] = f32_to_bf16(engf[i]);
        out.data = dst; out.bytes = bytes; out.ne0 = L.in(); out.ne1 = oc; out.elements = elems;
        out.kind = WeightKind::Bf16InF32;
        dst += (bytes + 255) & ~(size_t)255;
        return true;
    }
    std::vector<float> f;
    try { im.read_f32(hf, f); } catch (const std::exception& e) { err = e.what(); return false; }
    if (r.vt == Vt::Norm1) for (float& x : f) x += 1.0f;
    else if (r.vt == Vt::NegExp) for (float& x : f) x = -std::exp(x);
    const StTensor* t = im.raw(hf);
    if (!t) { err = "exl3: missing tensor " + hf; return false; }
    const std::vector<int64_t>& sh = t->shape;
    int64_t ne0 = 0, ne1 = 0; std::vector<float> engf;
    if (r.xf == Xf::Swap) { ne0 = sh[1]; ne1 = sh[0]; engf = f; }
    else if (r.xf == Xf::Conv1d) { ne0 = sh[sh.size() - 1]; ne1 = sh[0]; engf = f; }
    else { ne0 = sh[0]; ne1 = sh.size() > 1 ? sh[1] : 0; engf = f; }
    const int64_t elems = (int64_t)engf.size();
    if (r.vr != Vr::None) {
        const int64_t n_k = g.ssm_k_heads, n_v = g.ssm_v_heads, v_per_k = n_v / n_k;
        int64_t off = 0, block = 0;
        if (r.vr == Vr::Out) block = elems / n_v;
        else if (r.vr == Vr::Conv) { const int64_t K = elems / g.ssm_conv_channels; block = (g.ssm_value_dim / n_v) * K; off = (g.ssm_conv_channels - g.ssm_value_dim) * K; }
        else { err = eng + ": this role's v reorder is EXL3-only"; return false; }
        if (block <= 0 || elems != off + n_v * block) { err = eng + ": v reorder does not tile"; return false; }
        reorder_v_blocks(engf.data(), off, n_v, block, n_k, v_per_k);
    }
    size_t bytes;
    if (r.form == Form::F32) { bytes = (size_t)elems * 4; std::memcpy(dst, engf.data(), bytes); }
    else if (r.form == Form::BF16) { bytes = (size_t)elems * 2; for (int64_t i = 0; i < elems; ++i) ((uint16_t*)dst)[i] = f32_to_bf16(engf[i]); }
    else { bytes = (size_t)elems * 2; for (int64_t i = 0; i < elems; ++i) ((uint16_t*)dst)[i] = f32_to_f16(engf[i]); }
    out.data = dst; out.bytes = bytes; out.ne0 = ne0; out.ne1 = ne1; out.elements = elems;
    out.kind = r.form == Form::F32 ? WeightKind::F32 : (r.form == Form::BF16 ? WeightKind::Bf16InF32 : WeightKind::F16InF32);
    dst += (bytes + 255) & ~(size_t)255;
    return true;
}

bool stage_exl3(Exl3Dense::Impl& im, const RoleSpec& r, const ModelGeometry& g, const std::string& hf,
                const std::string& eng, WeightTable& wt, std::string& err) {
    if (!im.model.has(hf)) { err = "exl3: no EXL3 linear " + hf; return false; }
    Exl3Linear L;
    try { L = im.model.linear(hf); } catch (const std::exception& e) { err = e.what(); return false; }
    const int words = L.words();
    int nj = L.nj;
    uint16_t *d_trellis, *d_suh, *d_svh;
    auto upload = [&](void* dst, const void* src, size_t bytes, const char* component) -> bool {
        const cudaError_t rc = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
        if (rc == cudaSuccess) return true;
        err = "exl3: " + eng + " " + component + " upload failed: " + cudaGetErrorString(rc);
        return false;
    };
    if (r.xf == Xf::SplitQ || r.xf == Xf::SplitK) {
        const bool q = r.xf == Xf::SplitQ;
        const int nj_new = q ? L.nj * 4 / 5 : L.nj / 5, j0 = q ? 0 : nj_new * 4;
        d_trellis = (uint16_t*)im.alloc((size_t)L.ki * nj_new * words * 2);
        std::vector<uint16_t> tmp((size_t)L.ki * nj_new * words);
        for (int i = 0; i < L.ki; ++i)
            for (int j = 0; j < nj_new; ++j)
                std::memcpy(&tmp[((size_t)i * nj_new + j) * words], L.trellis + ((size_t)i * L.nj + j0 + j) * words, (size_t)words * 2);
        if (!upload(d_trellis, tmp.data(), tmp.size() * 2, "trellis")) return false;
        d_suh = (uint16_t*)im.alloc((size_t)L.in() * 2);
        if (!upload(d_suh, L.suh, (size_t)L.in() * 2, "suh")) return false;
        d_svh = (uint16_t*)im.alloc((size_t)nj_new * 16 * 2);
        if (!upload(d_svh, L.svh + (size_t)j0 * 16, (size_t)nj_new * 16 * 2, "svh")) return false;
        nj = nj_new;
    } else {
        std::vector<uint16_t> h_trellis(L.trellis, L.trellis + (size_t)L.ki * L.nj * words);
        std::vector<uint16_t> h_suh(L.suh, L.suh + (size_t)L.in());
        std::vector<uint16_t> h_svh(L.svh, L.svh + (size_t)L.out());
        const int64_t n_k = g.ssm_k_heads, n_v = g.ssm_v_heads, v_per_k = n_v / n_k;
        const int64_t tiles_per_head = g.ssm_state_size / 16;
        if (r.vr == Vr::Out || r.vr == Vr::OutV) {
            const int64_t j0 = r.vr == Vr::OutV ? (g.ssm_conv_channels - g.ssm_value_dim) / 16 : 0;
            for (int i = 0; i < L.ki; ++i)
                reorder_v_blocks(h_trellis.data() + (size_t)i * L.nj * words, j0 * words, n_v, tiles_per_head * words, n_k, v_per_k);
            reorder_v_blocks(h_svh.data(), j0 * 16, n_v, g.ssm_state_size, n_k, v_per_k);
        } else if (r.vr == Vr::In) {
            reorder_v_blocks(h_trellis.data(), 0, n_v, tiles_per_head * (int64_t)L.nj * words, n_k, v_per_k);
            reorder_v_blocks(h_suh.data(), 0, n_v, g.ssm_state_size, n_k, v_per_k);
        } else if (r.vr != Vr::None) { err = eng + ": v reorder not implemented for EXL3"; return false; }
        d_trellis = (uint16_t*)im.alloc((size_t)L.ki * L.nj * words * 2);
        d_suh = (uint16_t*)im.alloc((size_t)L.in() * 2);
        d_svh = (uint16_t*)im.alloc((size_t)L.out() * 2);
        if (!upload(d_trellis, h_trellis.data(), h_trellis.size() * 2, "trellis")) return false;
        if (!upload(d_suh, h_suh.data(), h_suh.size() * 2, "suh")) return false;
        if (!upload(d_svh, h_svh.data(), h_svh.size() * 2, "svh")) return false;
    }
    im.exl3_bytes += (uint64_t)L.ki * nj * words * 2 + (uint64_t)L.in() * 2 + (uint64_t)nj * 16 * 2;
    auto* m = new strata::kernels::Exl3Mat;
    m->trellis = d_trellis; m->suh = d_suh; m->svh = d_svh;
    m->ki = L.ki; m->nj = nj; m->bits = L.bits; m->frac = L.frac; m->cb = L.cb;
    WeightRef w;
    w.exl3 = m; w.ne0 = L.in(); w.ne1 = nj * 16; w.elements = (int64_t)L.in() * nj * 16;
    w.kind = WeightKind::Verbatim;
    wt.set(eng, w);
    return true;
}

}  // namespace

bool Exl3Dense::build(const std::string& model_dir, WeightTable& wt, const ModelGeometry& g,
                      std::string& err, int64_t layer_lo, int64_t layer_hi, bool load_embed) {
    try {
        impl_.reset(new Impl(model_dir));
        Impl& im = *impl_;
        if (layer_hi < 0) layer_hi = g.n_layers;
        struct Staged { const RoleSpec* r; std::string hf, engine; };
        std::vector<Staged> staged;
        auto add = [&](const RoleSpec& r, const std::string& hf, const std::string& engine) {
            if (!r.exl3) staged.push_back({&r, hf, engine});
        };
        for (const RoleSpec& r : kGlobal)
            if (load_embed || std::strcmp(r.engine, "token_embd.weight") != 0) add(r, r.hf, r.engine);
        // the PLE block lives at layer 1: only the stage that runs layer 1 reads it
        if (layer_lo <= 1 && layer_hi > 1) for (const RoleSpec& r : kPle) add(r, r.hf, r.engine);
        for (int64_t layer = layer_lo; layer < layer_hi; ++layer) {
            const bool qsa = is_qsa_layer(g, layer);
            const std::string lp = kLayerPrefix + std::to_string(layer) + ".";
            const std::string ep = "blk." + std::to_string(layer) + ".";
            for (const RoleSpec& r : kCommon) add(r, lp + r.hf, ep + r.engine);
            const RoleSpec* arr = qsa ? kQsa : kGdn;
            const size_t n = qsa ? sizeof kQsa / sizeof kQsa[0] : sizeof kGdn / sizeof kGdn[0];
            for (size_t i = 0; i < n; ++i) {
                const RoleSpec& r = arr[i];
                if (r.qsa_only && !qsa) continue;
                if (r.gdn_only && qsa) continue;
                add(r, lp + r.hf, ep + r.engine);
            }
        }
        // size + stage the non-EXL3 arena.  The BF16 token embedding (248k x 2560, 1.27 GB) is only ever gathered a few
        // rows a token: it lives in mapped pinned host memory (one copy for every stage of the process), so its VRAM goes
        // to the expert cache (STRATA_EXL3_EMBED_HOST=0 keeps it in the arena)
        static const bool embed_host = [] { const char* e = std::getenv("STRATA_EXL3_EMBED_HOST"); return !(e != nullptr && e[0] == '0'); }();
        auto host_side = [&](const Staged& s) { return embed_host && s.engine == "token_embd.weight"; };
        uint64_t need = 0;
        for (const Staged& s : staged) {
            if (host_side(s)) continue;
            if (s.r->deq) {
                Exl3Linear L = im.model.linear(s.hf);
                const uint64_t oc = s.r->xf == Xf::SplitQ ? L.out() * 4 / 5 : L.out() / 5;
                need += ((uint64_t)L.in() * oc * 2 + 255) & ~(uint64_t)255;
                continue;
            }
            const StTensor* t = im.raw(s.hf);
            if (!t) { err = "exl3: missing tensor " + s.hf; return false; }
            need += (t->nelem() * (s.r->form == Form::F32 ? 4 : 2) + 255) & ~(uint64_t)255;
        }
        std::vector<uint8_t> host_arena((size_t)need);
        uint8_t* dst = host_arena.data();
        std::vector<std::pair<std::string, uint64_t>> placed;
        for (const Staged& s : staged) {
            if (host_side(s)) {
                struct Shared { std::string key; void* host = nullptr; size_t bytes = 0; };
                static Shared sh;   // the stages of one process load the same table
                const StTensor* t = im.raw(s.hf);
                if (!t) { err = "exl3: missing tensor " + s.hf; return false; }
                const size_t bytes = (size_t) (t->nelem() * 2 + 255) & ~(size_t) 255;
                WeightRef w;
                std::vector<uint8_t> tmp(bytes);
                uint8_t* d2 = tmp.data();
                if (!stage_role(im, *s.r, g, s.hf, s.engine, d2, w, err)) return false;
                if (sh.host == nullptr || sh.key != s.hf || sh.bytes != bytes) {
                    void* hp = nullptr;
                    if (cudaHostAlloc(&hp, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess || hp == nullptr) {
                        (void) cudaGetLastError();
                        err = "exl3: the mapped host embedding could not be allocated (STRATA_EXL3_EMBED_HOST=0 keeps it in VRAM)";
                        return false;
                    }
                    std::memcpy(hp, tmp.data(), bytes);
                    sh.key = s.hf; sh.host = hp; sh.bytes = bytes;
                }
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, sh.host, 0) != cudaSuccess || dp == nullptr) {
                    (void) cudaGetLastError();
                    err = "exl3: the mapped host embedding has no device address";
                    return false;
                }
                w.data = dp;
                wt.set(s.engine, w);
                std::fprintf(stderr, "strata generate: EXL3 token embedding in mapped host memory (%.2f GiB, shared by the stages)\n",
                             (double) bytes / (1024.0 * 1024.0 * 1024.0));
                continue;
            }
            WeightRef w;
            if (!stage_role(im, *s.r, g, s.hf, s.engine, dst, w, err)) return false;
            placed.emplace_back(s.engine, (uint64_t)((const uint8_t*)w.data - host_arena.data()));
            w.data = nullptr;
            wt.set(s.engine, w);
        }
        im.release_deq_cache();   // every deq role is staged; do not hold the last reconstructed weight
        uint8_t* arena = (uint8_t*)im.alloc((size_t)need);
        im.arena_bytes = need;
        if (cudaMemcpy(arena, host_arena.data(), (size_t)need, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "exl3: arena upload failed"; return false;
        }
        for (const auto& p : placed) { WeightRef w = *wt.find(p.first); w.data = arena + p.second; wt.set(p.first, w); }

        // EXL3 linears: lossless trellis upload (no requantization).
        for (const RoleSpec& r : kGlobal)
            if (r.exl3 && !stage_exl3(im, r, g, r.hf, r.engine, wt, err)) return false;
        for (int64_t layer = layer_lo; layer < layer_hi; ++layer) {
            const bool qsa = is_qsa_layer(g, layer);
            const std::string lp = kLayerPrefix + std::to_string(layer) + ".";
            const std::string ep = "blk." + std::to_string(layer) + ".";
            auto for_each = [&](const RoleSpec* arr, size_t n) -> bool {
                for (size_t i = 0; i < n; ++i) {
                    const RoleSpec& r = arr[i];
                    if (!r.exl3 || (r.qsa_only && !qsa) || (r.gdn_only && qsa)) continue;
                    if (!stage_exl3(im, r, g, lp + r.hf, ep + r.engine, wt, err)) return false;
                }
                return true;
            };
            if (!for_each(kCommon, sizeof kCommon / sizeof kCommon[0])) return false;
            if (!for_each(qsa ? kQsa : kGdn, qsa ? sizeof kQsa / sizeof kQsa[0] : sizeof kGdn / sizeof kGdn[0])) return false;
        }
        if (layer_lo == 0 && layer_hi == g.n_layers) { if (!check_all(wt, g, err)) return false; }
        else for (int64_t layer = layer_lo; layer < layer_hi; ++layer) if (!check_layer(wt, g, layer, err)) return false;
        return true;
    } catch (const std::exception& e) { err = std::string("exl3: ") + e.what(); return false; }
}

}  // namespace strata::core