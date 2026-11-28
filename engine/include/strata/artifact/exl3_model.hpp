// include/strata/artifact/exl3_model.hpp - multi-shard EXL3 model accessor (native shards only).
//
// An EXL3 model is a set of safetensors shards plus `model.safetensors.index.json` (tensor -> shard).
// Every quantized linear is `prefix.trellis` (I16 [ki,nj,16*K]), `prefix.suh`/`prefix.svh` (F16) and a
// `prefix.mul1` / `prefix.mcg` marker.  This resolves a linear across shards and hands back the raw
// pointers the decode kernels take.  Shards are mmap'd lazily and never copied.
//
// PORTED for the Strata PR20 EXL3 weight-format integration from the Strata-EXL3 fork
// (https://github.com/nasone32/Strata-EXL3-fork, commit 3069c310e4777249706500be3f6c1725c02ac1eb,
// MIT).  The fork's optional `Exl3ExpertBacking` (a separately managed packed-expert cache) is
// deliberately NOT ported: EXL3-PORT-GUIDE.md §1/§2 forbids a parallel resident/LRU arena.  This
// accessor reads the ORIGINAL safetensors bytes losslessly; Strata's existing FileExpertSource /
// ExpertCache own residency.  `locate()` exposes the file byte range so those paths can pread the
// same bytes without a second copy.
#pragma once

#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "strata/artifact/safetensors.hpp"

namespace strata {

// Physical compressed EXL3 trellis layout.  Native is the safetensors order; this accessor only ever
// produces Native (the fork's Band8 repack lived in the unported backing cache).
enum class Exl3TrellisLayout : uint32_t {
    Native = 0,
    Band8 = 1,
};

struct Exl3Linear {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0;
    // Fractional bitrates are half-integer K = KA + 0.5: an alternating KA / KA+1-bit trellis step per
    // stored position (exllamav3 frac.cuh, MASK 0xAAAA).  `bits` carries KA and `frac` the extra half,
    // so K = bits + frac * 0.5; integer-K files keep frac == 0.
    int frac = 0;
    int cb = 2;                        // 0=3inst, 1=mcg, 2=mul1
    Exl3TrellisLayout layout = Exl3TrellisLayout::Native;
    int in() const { return ki * 16; }
    int out() const { return nj * 16; }
    /// uint16 words per 256-weight tile: 16*K (40 for K=2.5 - NOT expressible as 256*bits/16).
    int words() const { return 16 * bits + 8 * frac; }
};

namespace exl3_detail {

// Parse the `weight_map` object of a safetensors index: {"tensor.name":"model-0000N-of-0000M.safetensors", ...}.
inline std::map<std::string, std::string> parse_weight_map(const std::string& json) {
    std::map<std::string, std::string> out;
    size_t p = json.find("\"weight_map\"");
    if (p == std::string::npos) throw std::runtime_error("index.json: no weight_map");
    p = json.find('{', p);
    if (p == std::string::npos) throw std::runtime_error("index.json: malformed weight_map");
    ++p;
    auto skip_ws = [&]() { while (p < json.size() && (json[p] == ' ' || json[p] == '\n' || json[p] == '\r' || json[p] == '\t')) ++p; };
    auto str = [&]() -> std::string {
        if (p >= json.size() || json[p] != '"') throw std::runtime_error("index.json: expected string");
        ++p;
        std::string s;
        while (p < json.size() && json[p] != '"') {
            if (json[p] == '\\' && p + 1 < json.size()) { ++p; }
            s.push_back(json[p++]);
        }
        ++p;
        return s;
    };
    skip_ws();
    if (json[p] == '}') return out;
    for (;;) {
        skip_ws();
        std::string key = str();
        skip_ws(); ++p;                        // ':'
        skip_ws();
        std::string val = str();
        out.emplace(std::move(key), std::move(val));
        skip_ws();
        if (json[p] == ',') { ++p; continue; }
        if (json[p] == '}') break;
        throw std::runtime_error("index.json: malformed weight_map entry");
    }
    return out;
}

}  // namespace exl3_detail

class Exl3Model {
public:
    explicit Exl3Model(const std::string& dir) : dir_(dir) {
        std::string path = dir + "/model.safetensors.index.json";
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("exl3: cannot open " + path);
        std::ostringstream ss;
        ss << in.rdbuf();
        weight_map_ = exl3_detail::parse_weight_map(ss.str());
    }

    bool has(const std::string& base) const { return weight_map_.count(base + ".trellis") != 0; }
    /// The shard path and the FILE byte range of a tensor, for readers that pread instead of touching the mmap.
    bool locate(const std::string& name, std::string& path, size_t& off, size_t& bytes) const {
        auto it = weight_map_.find(name);
        if (it == weight_map_.end()) return false;
        const SafetensorsFile& sf = shard(it->second);
        const StTensor* t = sf.find(name);
        if (t == nullptr) return false;
        path = dir_ + "/" + it->second;
        off = sf.data_offset() + t->begin;
        bytes = t->nbytes();
        return true;
    }
    size_t tensor_count() const { return weight_map_.size(); }

    /// Unmap every shard this accessor opened.  Later lookups lazily re-map.
    void close_shards() { shards_.clear(); }

    /// Shape/dtype of ANY indexed tensor (nullptr when absent): the non-trellis roles (norms,
    /// routers, embeddings) never go through linear(), but a manifest validates them the same way.
    const StTensor* meta(const std::string& name) const {
        auto it = weight_map_.find(name);
        if (it == weight_map_.end()) return nullptr;
        return shard(it->second).find(name);
    }

    /// The mapped data pointer of ANY indexed tensor (nullptr when absent): the dense loader reads
    /// the non-EXL3 roles (embeddings, norms, router, ...) straight from the shard mapping.
    const uint8_t* tensor_data(const std::string& name) const {
        auto it = weight_map_.find(name);
        if (it == weight_map_.end()) return nullptr;
        const SafetensorsFile& sf = shard(it->second);
        const StTensor* t = sf.find(name);
        return t ? sf.data(*t) : nullptr;
    }

    Exl3Linear linear(const std::string& base) const {
        auto tr = tensor(base + ".trellis");
        auto suh = tensor(base + ".suh");
        auto svh = tensor(base + ".svh");
        // Validate before narrowing dimensions or letting a decode kernel read the mapped bytes.
        // A half-integer K must not be silently rounded down to an integer K.  The last dim is a
        // multiple of 8 iff K is a multiple of 0.5; the 16K-bit tile stays a whole number of uint16
        // words because K is half-integer, never thirds.
        if (tr->dtype != "I16" || tr->shape.size() != 3 ||
            tr->shape[0] <= 0 || tr->shape[1] <= 0 ||
            tr->shape[0] > std::numeric_limits<int>::max() / 16 ||
            tr->shape[1] > std::numeric_limits<int>::max() / 16 ||
            tr->shape[0] % 8 != 0 || tr->shape[1] % 8 != 0 ||
            tr->shape[2] < 16 || tr->shape[2] > 128 || tr->shape[2] % 8 != 0) {
            throw std::runtime_error("exl3: " + base +
                ": need I16 trellis [in/16,out/16,16*K], H128-aligned dimensions and K=1..8 in 0.5 steps");
        }
        if (suh->dtype != "F16" || svh->dtype != "F16" ||
            suh->shape != std::vector<int64_t>{tr->shape[0] * 16} ||
            svh->shape != std::vector<int64_t>{tr->shape[1] * 16}) {
            throw std::runtime_error("exl3: " + base + ": need F16 suh[in] and svh[out]");
        }
        if (weight_map_.count(base + ".bias")) {
            throw std::runtime_error("exl3: " + base + ": biased EXL3 linears are not supported");
        }
        Exl3Linear L;
        L.trellis = (const uint16_t*)data(*tr);
        L.suh = (const uint16_t*)data(*suh);
        L.svh = (const uint16_t*)data(*svh);
        L.ki = (int)tr->shape[0];
        L.nj = (int)tr->shape[1];
        L.bits = (int)(tr->shape[2] / 16);
        L.frac = (int)((tr->shape[2] % 16) / 8);   // 0 or 1: K = bits + frac/2
        L.cb = weight_map_.count(base + ".mul1") ? 2 : weight_map_.count(base + ".mcg") ? 1 : 0;
        if (L.frac != 0 && L.cb != 2)
            throw std::runtime_error("exl3: " + base + ": half-integer K " +
                std::to_string(L.bits + 0.5) + " requires the mul1 codebook");
        return L;
    }

private:
    const SafetensorsFile& shard(const std::string& name) const {
        auto it = shards_.find(name);
        if (it != shards_.end()) return *it->second;
        auto f = std::make_unique<SafetensorsFile>(dir_ + "/" + name);
        auto* raw = f.get();
        shards_.emplace(name, std::move(f));
        return *raw;
    }
    const StTensor* tensor(const std::string& name) const {
        auto it = weight_map_.find(name);
        if (it == weight_map_.end()) throw std::runtime_error("exl3: no tensor " + name);
        const StTensor* t = shard(it->second).find(name);
        if (!t) throw std::runtime_error("exl3: tensor " + name + " not in " + it->second);
        return t;
    }
    const uint8_t* data(const StTensor& t) const {
        auto it = weight_map_.find(t.name);
        return shard(it->second).data(t);
    }

    std::string dir_;
    std::map<std::string, std::string> weight_map_;
    mutable std::map<std::string, std::unique_ptr<SafetensorsFile>> shards_;
};

}  // namespace strata