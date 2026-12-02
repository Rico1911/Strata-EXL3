// include/strata/artifact/exl3_blob_source.hpp - index-only EXL3 expert blob reader (lossless).
//
// The EXL3-PORT-GUIDE.md §2.B preferred first prototype: NO 56 GiB experts.bin copy.  This reads an
// expert's nine planes (gate/up/down trellis/suh/svh) straight from the ORIGINAL safetensors shards
// by FILE BYTE RANGE (Exl3Model::locate -> pread) and copies them into the canonical blob layout
// (core/exl3_format.hpp).  The bytes are the original trellis bytes, never requantized.  This is the
// data-source adapter the existing FileExpertSource EXL3 extension delegates to: copy_blob fills the
// same canonical blob the ExpertCache / ExpertPool already consume, so resident/exchange/lend logic
// sees identical bytes.  Offsets are blob-relative; no global GPU pointers.
//
// Part of the Strata PR20 EXL3 port; uses the MIT Strata-EXL3-fork Exl3Model accessor.
#pragma once

#include "strata/artifact/exl3_model.hpp"
#include "strata/core/exl3_format.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace strata {

class Exl3BlobReader {
public:
    explicit Exl3BlobReader(const std::string& dir, int n_embd = 2560, int n_ff = 640,
                            int bits = 4, int cb = strata::core::kExl3CbMul1)
        : model_(dir) {
        ok_ = strata::core::exl3_expert_layout(n_embd, n_ff, bits, 0, cb, desc_);
    }

    bool ok() const { return ok_; }
    const strata::core::Exl3ExpertDesc& desc() const { return desc_; }
    uint64_t blob_bytes() const { return desc_.blob_bytes; }

    /// Copy one expert's canonical blob into `dst` (blob_bytes() of them) by pread of the nine planes
    /// from their shard file ranges.  Thread-safe (each call opens its own handles).  False on a
    /// missing tensor / short read.  `dst` must have blob_bytes() room.
    bool copy_blob(int layer, int expert, uint8_t* dst) const {
        const char* rn[3] = {"gate_proj", "up_proj", "down_proj"};
        const strata::core::Exl3RoleDesc* rd[3] = {&desc_.gate, &desc_.up, &desc_.down};
        for (int r = 0; r < 3; ++r) {
            const std::string base = "model.language_model.layers." + std::to_string(layer) +
                                     ".mlp.experts." + std::to_string(expert) + "." + rn[r];
            if (!pread_plane(base + ".trellis", dst + rd[r]->trellis_off, rd[r]->trellis_bytes())) return false;
            if (!pread_plane(base + ".suh", dst + rd[r]->suh_off, rd[r]->suh_bytes())) return false;
            if (!pread_plane(base + ".svh", dst + rd[r]->svh_off, rd[r]->svh_bytes())) return false;
        }
        return true;
    }

    /// The same for experts under another module, e.g. "mtp.layers.0.mlp.experts." (the MTP head's 512 experts).
    bool copy_blob_prefixed(const std::string& experts_prefix, int expert, uint8_t* dst) const {
        const char* rn[3] = {"gate_proj", "up_proj", "down_proj"};
        const strata::core::Exl3RoleDesc* rd[3] = {&desc_.gate, &desc_.up, &desc_.down};
        for (int r = 0; r < 3; ++r) {
            const std::string base = experts_prefix + std::to_string(expert) + "." + rn[r];
            if (!pread_plane(base + ".trellis", dst + rd[r]->trellis_off, rd[r]->trellis_bytes())) return false;
            if (!pread_plane(base + ".suh", dst + rd[r]->suh_off, rd[r]->suh_bytes())) return false;
            if (!pread_plane(base + ".svh", dst + rd[r]->svh_off, rd[r]->svh_bytes())) return false;
        }
        return true;
    }

    /// The mmap pointer path (zero-copy assemble) for comparison / the mapped tier: copies from the
    /// accessor's mapped planes.  Same canonical layout, same bytes as copy_blob; fails closed when a
    /// mapped tensor's geometry does not match this reader's descriptor.
    bool copy_blob_mapped(int layer, int expert, uint8_t* dst) const {
        const char* rn[3] = {"gate_proj", "up_proj", "down_proj"};
        const strata::core::Exl3RoleDesc* rd[3] = {&desc_.gate, &desc_.up, &desc_.down};
        for (int r = 0; r < 3; ++r) {
            const std::string base = "model.language_model.layers." + std::to_string(layer) +
                                     ".mlp.experts." + std::to_string(expert) + "." + rn[r];
            Exl3Linear L;
            try { L = model_.linear(base); } catch (...) { return false; }
            // The copy lengths come from desc_, not from the tensor, so a tensor that disagrees with
            // the canonical layout must be refused here: memcpy would otherwise truncate a plane or
            // copy the neighbouring tensor's bytes and still report success. Reject codebook mismatch too.
            // The pread path checks byte lengths only; full inventory validation is separate. (The data
            // pointers are never null for a tensor linear() accepted; the check states the contract.)
            if (!L.trellis || !L.suh || !L.svh ||
                L.ki != rd[r]->ki || L.nj != rd[r]->nj ||
                L.bits != rd[r]->bits || L.frac != rd[r]->frac || L.cb != rd[r]->cb) {
                return false;
            }
            std::memcpy(dst + rd[r]->trellis_off, L.trellis, rd[r]->trellis_bytes());
            std::memcpy(dst + rd[r]->suh_off, L.suh, rd[r]->suh_bytes());
            std::memcpy(dst + rd[r]->svh_off, L.svh, rd[r]->svh_bytes());
        }
        return true;
    }

private:
    bool pread_plane(const std::string& name, uint8_t* dst, uint64_t bytes) const {
        std::string path; size_t off = 0, nb = 0;
        if (!model_.locate(name, path, off, nb)) return false;
        if (nb != bytes) return false;
#if defined(_WIN32)
        FILE* f = nullptr;
        _wfopen_s(&f, std::filesystem::u8path(path).wstring().c_str(), L"rb");
#else
        FILE* f = std::fopen(path.c_str(), "rb");
#endif
        if (!f) return false;
#if defined(_WIN32)
        const bool seek_ok = _fseeki64(f, (long long)off, SEEK_SET) == 0;
#else
        const bool seek_ok = fseeko(f, (off_t)off, SEEK_SET) == 0;
#endif
        const size_t got = seek_ok ? std::fread(dst, 1, (size_t)bytes, f) : 0;
        std::fclose(f);
        return got == bytes;
    }

    Exl3Model model_;
    strata::core::Exl3ExpertDesc desc_;
    bool ok_ = false;
};

}  // namespace strata