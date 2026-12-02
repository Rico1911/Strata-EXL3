// tests/exl3_manifest_inventory_test.cpp - the EXL3 manifest must validate EVERY routed expert
// role against the canonical blob descriptor, not a sample of four experts per layer.
//
// Finding R01-6d19e79082e244dc#1: exl3_manifest checked experts {0,1,255,511} per layer (576 of
// 48*512*3 = 73,728 role groups) and then emitted ONE `routed_blob` layout + `routed_total` for all
// 512 experts.  A non-probed expert whose trellis carries the canonical BYTE COUNT but a different
// [in/16,out/16] passes the sample and also passes the production pread fetch
// (Exl3BlobReader::copy_blob -> pread_plane compares only nb == bytes), so it would decode with the
// canonical ki/nj.  A missing `.mul1` marker likewise passes and decodes with the wrong codebook.
//
// Synthetic safetensors, CPU only, no model (L=2, NE=512, H=256, FF=128, K=2): every case builds the
// full inventory, corrupts ONE role that the old probe set never touches, and requires the full
// audit to fail while the old 4-expert sample still accepts.  The valid fixture pins that the audit
// covers all 3,072 role groups and returns true.
#include "strata/artifact/exl3_manifest_check.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata;
using namespace strata::core;

namespace {

constexpr int kLayers = 2;
constexpr int kExperts = 512;
constexpr int kHidden = 256;
constexpr int kFf = 128;
constexpr int kBits = 2;

struct Tensor {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

Tensor mk(std::string name, std::string dtype, std::vector<int64_t> shape, std::vector<uint8_t> bytes) {
    Tensor t;
    t.name = std::move(name);
    t.dtype = std::move(dtype);
    t.shape = std::move(shape);
    t.bytes = std::move(bytes);
    return t;
}

void put16(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back((uint8_t) (x & 0xFF));
    v.push_back((uint8_t) (x >> 8));
}

std::vector<uint8_t> plane_u16(size_t words, uint32_t seed) {
    std::vector<uint8_t> b;
    b.reserve(words * 2);
    uint32_t x = seed | 1u;
    for (size_t i = 0; i < words; ++i) {
        x = x * 1664525u + 1013904223u;
        put16(b, (uint16_t) (x >> 16));
    }
    return b;
}

void write_bytes(const fs::path& p, const std::vector<uint8_t>& bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + p.string());
    f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize) bytes.size());
    if (!f) throw std::runtime_error("short write " + p.string());
}

std::string header_json(const std::vector<Tensor>& ts) {
    std::ostringstream os;
    os << "{";
    size_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i != 0) os << ",";
        os << "\"" << ts[i].name << "\":{\"dtype\":\"" << ts[i].dtype << "\",\"shape\":[";
        for (size_t d = 0; d < ts[i].shape.size(); ++d) {
            if (d != 0) os << ",";
            os << ts[i].shape[d];
        }
        os << "],\"data_offsets\":[" << off << "," << (off + ts[i].bytes.size()) << "]}";
        off += ts[i].bytes.size();
    }
    os << "}";
    return os.str();
}

std::string index_json(const std::vector<Tensor>& ts, const std::string& shard) {
    std::ostringstream os;
    os << "{\"weight_map\":{";
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i != 0) os << ",";
        os << "\"" << ts[i].name << "\":\"" << shard << "\"";
    }
    os << "}}";
    return os.str();
}

void write_model(const fs::path& dir, const std::vector<Tensor>& ts) {
    fs::create_directories(dir);
    const std::string shard_name = "model-00001-of-00001.safetensors";
    const std::string header = header_json(ts);
    std::vector<uint8_t> file;
    file.reserve(8 + header.size());
    const uint64_t hlen = (uint64_t) header.size();
    for (int i = 0; i < 8; ++i) file.push_back((uint8_t) ((hlen >> (8 * i)) & 0xFF));
    file.insert(file.end(), header.begin(), header.end());
    for (const auto& t : ts) file.insert(file.end(), t.bytes.begin(), t.bytes.end());
    write_bytes(dir / shard_name, file);
    const std::string index = index_json(ts, shard_name);
    write_bytes(dir / "model.safetensors.index.json", std::vector<uint8_t>(index.begin(), index.end()));
}

std::string expert_prefix(int layer, int expert) {
    return "model.language_model.layers." + std::to_string(layer) + ".mlp.experts." +
           std::to_string(expert) + ".";
}

// The full inventory: kLayers * kExperts * 3 roles, each role one .trellis/.suh/.svh plane and one
// .mul1 marker, exactly as the Flash-Next pack lays them out (scaled down).
std::vector<Tensor> make_fixture() {
    std::vector<Tensor> ts;
    ts.reserve((size_t) kLayers * kExperts * 12);
    Exl3ExpertDesc desc;
    if (!exl3_expert_layout(kHidden, kFf, kBits, 0, kExl3CbMul1, desc))
        throw std::runtime_error("fixture geometry rejected by exl3_expert_layout");
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            const std::string p = expert_prefix(l, e);
            auto role = [&](const char* name, const Exl3RoleDesc& r, uint32_t seed) {
                const std::string base = p + name;
                ts.push_back(mk(base + ".trellis", "I16", {r.ki, r.nj, r.words()},
                                plane_u16((size_t) r.ki * r.nj * r.words(), seed)));
                ts.push_back(mk(base + ".suh", "F16", {r.in()}, plane_u16((size_t) r.in(), seed + 1)));
                ts.push_back(mk(base + ".svh", "F16", {r.out()}, plane_u16((size_t) r.out(), seed + 2)));
                ts.push_back(mk(base + ".mul1", "U8", {1}, std::vector<uint8_t>{0x2D}));
            };
            role("gate_proj", desc.gate, 0x10000u + 977u * (uint32_t) (l * kExperts + e));
            role("up_proj", desc.up, 0x20000u + 977u * (uint32_t) (l * kExperts + e));
            role("down_proj", desc.down, 0x30000u + 977u * (uint32_t) (l * kExperts + e));
        }
    }
    return ts;
}

Tensor& find_tensor(std::vector<Tensor>& ts, const std::string& name) {
    for (auto& t : ts) if (t.name == name) return t;
    throw std::runtime_error("fixture has no tensor " + name);
}

void erase_tensor(std::vector<Tensor>& ts, const std::string& name) {
    for (size_t i = 0; i < ts.size(); ++i) {
        if (ts[i].name == name) { ts.erase(ts.begin() + (std::ptrdiff_t) i); return; }
    }
    throw std::runtime_error("fixture has no tensor " + name);
}

// The OLD manifest logic, verbatim in shape: experts {0,1,255,511} of every layer, dtype/shape family
// through linear(), then the descriptor fields and the plane byte counts.  Used only as the
// discriminating control: it must ACCEPT the corrupt fixtures below.
bool legacy_sample_ok(const Exl3Model& m, const Exl3ExpertDesc& desc) {
    const int probe_experts[] = {0, 1, 255, 511};
    const Exl3RoleDesc* roles[3] = {&desc.gate, &desc.up, &desc.down};
    const char* rn[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int l = 0; l < kLayers; ++l) {
        for (int e : probe_experts) {
            for (int r = 0; r < 3; ++r) {
                const std::string base = expert_prefix(l, e) + rn[r];
                Exl3Linear lin;
                try { lin = m.linear(base); }
                catch (const std::exception&) { return false; }
                const Exl3RoleDesc& want = *roles[r];
                if (lin.in() != want.in() || lin.out() != want.out() || lin.bits != want.bits ||
                    lin.frac != want.frac || lin.cb != want.cb) return false;
                const StTensor* tr = m.meta(base + ".trellis");
                const StTensor* su = m.meta(base + ".suh");
                const StTensor* sv = m.meta(base + ".svh");
                if (!tr || !su || !sv) return false;
                if (tr->nbytes() != want.trellis_bytes() || su->nbytes() != want.suh_bytes() ||
                    sv->nbytes() != want.svh_bytes()) return false;
            }
        }
    }
    return true;
}

int g_fails = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fails;
}

struct Case {
    const char* label;
    const char* must_name;   // text the audit error must contain
    std::function<void(std::vector<Tensor>&)> corrupt;
    // Optional: a plane of the corrupted role that must keep the canonical byte count, so the case
    // stays length-valid for Exl3BlobReader::pread_plane (nb == bytes).
    std::string probe_tensor;
    uint64_t same_bytes = 0;
};

}  // namespace

int main(int argc, char** argv) {
    fs::path root;
    bool owned_root = false;
    if (argc > 1) {
        root = fs::u8path(argv[1]);
        fs::create_directories(root);
    } else {
        const auto stamp = (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
        root = fs::temp_directory_path() / ("strata_exl3_inventory_" + std::to_string(stamp));
        owned_root = true;
    }

    Exl3ExpertDesc desc;
    if (!exl3_expert_layout(kHidden, kFf, kBits, 0, kExl3CbMul1, desc)) {
        std::printf("FAIL setup: canonical descriptor\n");
        return 1;
    }

    std::vector<Case> cases = {
        {"valid inventory", "",
         [](std::vector<Tensor>&) {}, "", 0},
        {"same-byte-count trellis shape (layer 1 expert 300 gate)", "layer 1 expert 300 gate_proj",
         [](std::vector<Tensor>& ts) {
             // [16,8,32] -> [8,16,32]: identical 8192 B, in/out swapped.  The old sample never looks
             // at expert 300 and pread_plane's nb == bytes still holds.
             Tensor& t = find_tensor(ts, expert_prefix(1, 300) + "gate_proj.trellis");
             t.shape = {8, 16, 32};
         }, expert_prefix(1, 300) + "gate_proj.trellis", desc.gate.trellis_bytes()},
        {"descriptor in/out disagreement (layer 1 expert 301 up)", "layer 1 expert 301 up_proj",
         [](std::vector<Tensor>& ts) {
             // ki/nj swapped WITH suh/svh that agree with the swapped trellis: linear() accepts
             // (in=128, out=256, K=2, mul1), so only the canonical descriptor comparison can
             // reject this role.  Expert 301 is outside the old probe set.
             const std::string p = expert_prefix(1, 301) + "up_proj";
             Tensor& tr = find_tensor(ts, p + ".trellis");
             tr.shape = {8, 16, 32};
             Tensor& su = find_tensor(ts, p + ".suh");
             su.shape = {kHidden / 2};
             su.bytes = plane_u16((size_t) kHidden / 2, 0x51A1u);
             Tensor& sv = find_tensor(ts, p + ".svh");
             sv.shape = {kFf * 2};
             sv.bytes = plane_u16((size_t) kFf * 2, 0x52B2u);
         }, "", 0},
        {"missing .mul1 codebook marker (layer 0 expert 7 up)", "layer 0 expert 7 up_proj",
         [](std::vector<Tensor>& ts) {
             erase_tensor(ts, expert_prefix(0, 7) + "up_proj.mul1");
         }, expert_prefix(0, 7) + "up_proj.trellis", desc.up.trellis_bytes()},
        {"missing plane tensor (layer 1 expert 2 down)", "layer 1 expert 2 down_proj",
         [](std::vector<Tensor>& ts) {
             erase_tensor(ts, expert_prefix(1, 2) + "down_proj.svh");
         }, "", 0},
        {"suh length disagreement (layer 0 expert 3 up)", "layer 0 expert 3 up_proj",
         [](std::vector<Tensor>& ts) {
             // suh F16 [128] where the trellis [16,8,32] implies [256]; linear() must refuse it.
             Tensor& t = find_tensor(ts, expert_prefix(0, 3) + "up_proj.suh");
             t.shape = {kHidden / 2};
             t.bytes = plane_u16((size_t) kHidden / 2, 0xABCDEFu);
         }, "", 0},
    };

    try {
        for (size_t i = 0; i < cases.size(); ++i) {
            const Case& c = cases[i];
            const fs::path dir = root / ("case" + std::to_string(i));
            std::vector<Tensor> ts = make_fixture();
            c.corrupt(ts);
            write_model(dir, ts);
            std::printf("-- %s (%zu tensors)\n", c.label, ts.size());

            Exl3Model model(dir.string());
            Exl3InventoryAudit audit;
            const bool ok = exl3_audit_routed_inventory(model, kLayers, kExperts, desc, audit);
            const bool legacy = legacy_sample_ok(model, desc);
            const long long expected = (long long) kLayers * kExperts * 3;
            const long long sampled = (long long) kLayers * 4 * 3;

            if (i == 0) {
                check(ok, "valid inventory: audit accepts");
                check(audit.checked == expected && audit.expected == expected,
                      "valid inventory: checked == expected == " + std::to_string(expected) + " role groups");
                check(legacy, "valid inventory: the old 4-expert sample also accepts");
                check(sampled * 100 / expected < 1,
                      "the old sample covers " + std::to_string(sampled) + "/" + std::to_string(expected) +
                          " role groups (<1 %)");
            } else {
                check(!ok, std::string(c.label) + ": audit REJECTS");
                check(!ok && audit.error.find(c.must_name) != std::string::npos,
                      std::string(c.label) + ": error names '" + c.must_name + "' (" + audit.error + ")");
                check(ok || audit.checked < expected,
                      std::string(c.label) + ": stops before certifying the inventory");
                check(legacy, std::string(c.label) + ": the old 4-expert sample ACCEPTS the same pack");
                if (c.same_bytes != 0) {
                    // The corrupted role keeps the canonical plane byte count, i.e. pread_plane's only
                    // check (nb == bytes) still passes for it.
                    const Tensor& t = find_tensor(ts, c.probe_tensor);
                    check(t.bytes.size() == c.same_bytes,
                          std::string(c.label) + ": plane keeps the canonical " +
                              std::to_string(c.same_bytes) + " B (length-valid for pread)");
                }
            }
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } catch (const std::exception& e) {
        std::printf("FAIL setup: %s\n", e.what());
        ++g_fails;
    }
    if (owned_root) {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    std::printf("EXL3 manifest full routed inventory: %s (%d failed checks)\n", g_fails ? "FAIL" : "PASS", g_fails);
    return g_fails ? 1 : 0;
}
