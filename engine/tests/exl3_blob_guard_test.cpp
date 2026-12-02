// tests/exl3_blob_guard_test.cpp - the mapped EXL3 blob path must fail closed when a plane's geometry
// disagrees with the caller's canonical descriptor.
//
// Finding R01-0896657cfc00a1d5#1: Exl3BlobReader::copy_blob_mapped() copied desc_-sized planes from
// the mapped tensors without comparing the Exl3Linear geometry (ki/nj/bits/frac) with the descriptor,
// while the pread sibling rejects exactly that mismatch ("nb != bytes").  A reader built with an
// n_embd/n_ff/bits that does not match the pack therefore returned true after writing a truncated
// plane (smaller desc) or bytes from the neighbouring tensors (larger desc) into the canonical blob.
//
// Synthetic safetensors, CPU only, no model: the shard holds one layer's two experts exactly as the
// Flash-Next pack lays them out (gate/up trellis I16 [160,40,64], down [40,160,64], suh/svh F16, one
// .mul1 marker per role) plus a 1 MiB pad, so an over-read by the unfixed path stays inside the
// mapping and is observable as a wrong return value instead of a fault.
#include "strata/artifact/exl3_blob_source.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata;
using namespace strata::core;

namespace {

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

// Deterministic uint16 plane bytes (suh/svh stand in for F16 bit patterns; the reader only memcpy's).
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

std::string expert_prefix(int expert) {
    return "model.language_model.layers.0.mlp.experts." + std::to_string(expert) + ".";
}

std::vector<Tensor> make_fixture() {
    std::vector<Tensor> ts;
    auto role = [&](const std::string& base, int in, int out, uint32_t seed) {
        const int ki = in / 16, nj = out / 16, k = 4;
        ts.push_back(mk(base + ".trellis", "I16", {ki, nj, 16 * k}, plane_u16((size_t) ki * nj * 16 * k, seed)));
        ts.push_back(mk(base + ".suh", "F16", {in}, plane_u16((size_t) in, seed + 1)));
        ts.push_back(mk(base + ".svh", "F16", {out}, plane_u16((size_t) out, seed + 2)));
        ts.push_back(mk(base + ".mul1", "U8", {1}, std::vector<uint8_t>{0x2D}));   // codebook marker
    };
    for (int e = 0; e < 2; ++e) {
        const std::string p = expert_prefix(e);
        role(p + "gate_proj", 2560, 640, 0x10000u + 97u * (uint32_t) e);
        role(p + "up_proj", 2560, 640, 0x20000u + 97u * (uint32_t) e);
        role(p + "down_proj", 640, 2560, 0x30000u + 97u * (uint32_t) e);
    }
    // Slack after the last real tensor: an unfixed over-read stays inside the mapping (no fault), so
    // the baseline is a wrong return value the test can report.  1 MiB covers the widest case below.
    ts.push_back(mk("__pad", "U8", {1048576}, std::vector<uint8_t>(1048576, 0)));
    return ts;
}

void write_model(const fs::path& dir, const std::vector<Tensor>& ts) {
    fs::create_directories(dir);
    const std::string shard_name = "model-00001-of-00001.safetensors";
    const std::string header = header_json(ts);
    std::vector<uint8_t> file;
    file.reserve(8 + header.size() + 3);
    const uint64_t hlen = (uint64_t) header.size();
    for (int i = 0; i < 8; ++i) file.push_back((uint8_t) ((hlen >> (8 * i)) & 0xFF));
    file.insert(file.end(), header.begin(), header.end());
    for (const auto& t : ts) file.insert(file.end(), t.bytes.begin(), t.bytes.end());
    write_bytes(dir / shard_name, file);
    const std::string index = index_json(ts, shard_name);
    write_bytes(dir / "model.safetensors.index.json", std::vector<uint8_t>(index.begin(), index.end()));
}

const Tensor& find_tensor(const std::vector<Tensor>& ts, const std::string& name) {
    for (const auto& t : ts) if (t.name == name) return t;
    throw std::runtime_error("fixture has no tensor " + name);
}

// The canonical blob built independently of the reader: gate{trellis,suh,svh} | up{...} | down{...}.
std::vector<uint8_t> expected_blob(const std::vector<Tensor>& ts, int expert) {
    std::vector<uint8_t> out;
    const char* roles[3] = {"gate_proj", "up_proj", "down_proj"};
    const char* planes[3] = {"trellis", "suh", "svh"};
    for (const char* r : roles) for (const char* p : planes) {
        const Tensor& t = find_tensor(ts, expert_prefix(expert) + r + "." + p);
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
    }
    return out;
}

int g_fails = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fails;
}

}  // namespace

int main(int argc, char** argv) {
    fs::path dir;
    bool owned_dir = false;
    if (argc > 1) {
        dir = fs::u8path(argv[1]);
    } else {
        const auto stamp = (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
        dir = fs::temp_directory_path() / ("strata_exl3_blob_guard_" + std::to_string(stamp));
        owned_dir = true;
    }
    try {
        const std::vector<Tensor> ts = make_fixture();
        write_model(dir, ts);
        std::printf("fixture: %s (%zu tensors)\n", dir.string().c_str(), ts.size());

        // 1. The matching reader (the Flash-Next geometry) is unchanged: both paths succeed and are
        //    byte-identical to the independently assembled canonical blob.
        Exl3BlobReader rd(dir.string());
        check(rd.ok(), "default reader layout");
        check(rd.blob_bytes() == 2476800u, "canonical blob size 2,476,800 B");
        for (int e = 0; e < 2; ++e) {
            std::vector<uint8_t> a(rd.blob_bytes()), b(rd.blob_bytes());
            const bool pa = rd.copy_blob(0, e, a.data());
            const bool pm = rd.copy_blob_mapped(0, e, b.data());
            check(pa && pm, "expert " + std::to_string(e) + ": pread and mapped both succeed");
            const std::vector<uint8_t> want = expected_blob(ts, e);
            check(want.size() == rd.blob_bytes(), "expert " + std::to_string(e) + ": expected blob size");
            check(a == want, "expert " + std::to_string(e) + ": pread blob == expected canonical bytes");
            check(b == want, "expert " + std::to_string(e) + ": mapped blob == expected canonical bytes");
        }

        // 2. A descriptor that disagrees with the tensors must be refused by BOTH paths.  pread
        //    already fails on nb != bytes; the mapped path must not return true after copying
        //    desc_-sized bytes off a plane that has a different geometry.
        auto rejects = [&](const char* label, Exl3BlobReader& m) {
            std::vector<uint8_t> d(m.blob_bytes(), 0xAB);
            const bool pread_ok = m.copy_blob(0, 0, d.data());
            const bool mapped_ok = m.copy_blob_mapped(0, 0, d.data());
            std::printf("  %s: desc blob %llu B, pread=%d mapped=%d\n", label,
                        (unsigned long long) m.blob_bytes(), (int) pread_ok, (int) mapped_ok);
            check(!pread_ok, std::string(label) + ": pread rejects the mismatch");
            check(!mapped_ok, std::string(label) + ": mapped rejects the mismatch");
        };
        {
            Exl3BlobReader wider(dir.string(), 2560, 768);   // nj 48 vs the tensor's 40 (over-read)
            rejects("n_ff=768", wider);
        }
        {
            Exl3BlobReader narrower(dir.string(), 2560, 512);   // nj 32 vs 40 (truncated blob)
            rejects("n_ff=512", narrower);
        }
        {
            Exl3BlobReader h(dir.string(), 2688, 640);   // ki 168 vs 160 (K/N only; n_ff unchanged)
            rejects("n_embd=2688", h);
        }
        {
            Exl3BlobReader k5(dir.string(), 2560, 640, 5);   // ki/nj equal, words 80 vs 64
            rejects("bits=5", k5);
        }
        {
            Exl3BlobReader wrong_cb(dir.string(), 2560, 640, 4, strata::core::kExl3CbMcg);
            std::vector<uint8_t> d(wrong_cb.blob_bytes(), 0xAB);
            check(wrong_cb.ok(), "alternate codebook descriptor is valid");
            check(!wrong_cb.copy_blob_mapped(0, 0, d.data()), "mapped rejects same-size wrong codebook");
        }
    } catch (const std::exception& e) {
        std::printf("FAIL setup: %s\n", e.what());
        ++g_fails;
    }
    if (owned_dir) {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    std::printf("EXL3 mapped blob descriptor guard: %s (%d failed checks)\n", g_fails ? "FAIL" : "PASS", g_fails);
    return g_fails ? 1 : 0;
}
