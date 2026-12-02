// include/strata/artifact/exl3_ngram_probe.hpp - the NG6 n-gram table gate of the EXL3 manifest tool.
//
// Finding R01-fc7c3d3cb149c4e1#3: exl3_manifest read the 8-byte safetensors header length straight out
// of ngram_embedding.safetensors, built std::string hdr(n, '\0') and searched two literal substrings
// for K=6, all before comparing n with the file size or any bound.  A corrupt or non-safetensors file
// therefore aborted the tool (uncaught std::length_error) or committed gigabytes of zeroed header, and
// a missing file, a truncated header or a K!=6 table only printed a line while the tool still wrote the
// manifest and reported PASS.  The engine's own PleTable::open_exl3 (src/kernels/ngram.cpp) fails on
// every one of those inputs, and EXL3-PORT-GUIDE.md P1 requires the format descriptor to cover NG6.
//
// This header checks the same file the same way, in the same order, before any allocation:
//   1. the file is at least 8 B, the length reads, 1 <= n <= 256 MiB (PleTable's own limit) and
//      8 + n <= file size (SafetensorsFile::open's check);
//   2. exactly n bytes are read and parsed by the safetensors HeaderParser (no second parser);
//   3. the single n-gram base is resolved and K is derived from the trellis word width exactly as
//      open_exl3 does it: head_bias F16 [16,160], head_offsets I64 [16], trellis I16 rank 2 with
//      (words-1)*16/160 == 6, rows = sum(shape[0]), nbytes == rows*words*2, every span inside the file.
//
// Header-only: the manifest tool and its CPU test link no extra object, and nothing in the engine
// includes this header, so the load path is untouched.
#pragma once

#include <cstdint>
#include <exception>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "strata/artifact/safetensors.hpp"

namespace strata {

// The Flash-Next NG6 contract (EXL3-PORT-GUIDE.md P1), the same fixed geometry exl3_manifest checks
// for every other tensor.  kExl3NgramMaxHeaderBytes is PleTable::open_exl3's limit: the manifest must
// never reject a header the engine accepts.
inline constexpr uint64_t kExl3NgramMaxHeaderBytes = 256ull << 20;
inline constexpr int kExl3NgramHeads = 16;        // PLE_N_HEADS (src/kernels/ngram.hpp: 16)
inline constexpr int kExl3NgramHeadDim = 160;     // PLE_HEAD_DIM (one hidden row, 16 heads)
inline constexpr int kExl3NgramBits = 6;          // the NG6 table's trellis bitrate

struct Exl3NgramProbe {
    bool ok = false;
    std::string error;        // empty exactly when ok
    uint64_t header_bytes = 0;
    uint64_t rows = 0;
    int bits = 0;
    int shards = 0;
};

namespace exl3_ngram_probe_detail {

inline bool fail(Exl3NgramProbe& out, const std::string& why) {
    out.ok = false;
    out.error = why;
    return false;
}

inline std::string num(uint64_t v) { return std::to_string(v); }

inline bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::string(suffix).size();
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

}  // namespace exl3_ngram_probe_detail

/// Validate <dir>/ngram_embedding.safetensors as the required K6 EXL3 n-gram table.
/// Never throws for file or header content: every rejection comes back as ok=false with `error`.
/// Returns header bytes, the derived bitrate/K, the total row count and the shard count on success.
inline Exl3NgramProbe exl3_probe_ng6_table(const std::string& path) {
    using namespace exl3_ngram_probe_detail;
    Exl3NgramProbe out;

    std::ifstream in(path, std::ios::binary);
    if (!in) return fail(out, "cannot open ngram_embedding.safetensors"), out;

    in.seekg(0, std::ios::end);
    const std::streamoff end = in.tellg();
    if (end < 8) return fail(out, "file is " + num((uint64_t)(end < 0 ? 0 : end)) +
                                    " B, smaller than the 8-byte safetensors header length"), out;
    const uint64_t file_bytes = (uint64_t) end;

    in.seekg(0);
    uint64_t n = 0;
    in.read(reinterpret_cast<char*>(&n), 8);
    if (!in) return fail(out, "cannot read the 8-byte safetensors header length"), out;
    if (n == 0) return fail(out, "safetensors header length is 0"), out;
    if (n > kExl3NgramMaxHeaderBytes)
        return fail(out, "header length " + num(n) + " B exceeds the " +
                             num(kExl3NgramMaxHeaderBytes) + " B (256 MiB) bound"), out;
    if (n > file_bytes - 8)
        return fail(out, "header length " + num(n) + " B exceeds the file's " + num(file_bytes - 8) +
                             " B of header space"), out;

    std::string hdr((size_t) n, '\0');
    in.read(&hdr[0], (std::streamsize) n);
    if (!in || (uint64_t) in.gcount() != n)
        return fail(out, "short header read: got " + num((uint64_t) in.gcount()) + " of " + num(n) + " B"), out;

    std::map<std::string, StTensor> tensors;
    try {
        tensors = safetensors_detail::HeaderParser(hdr.data(), hdr.data() + n).parse();
    } catch (const std::exception& e) {
        return fail(out, std::string("header JSON: ") + e.what()), out;
    }

    out.header_bytes = n;
    const uint64_t data_bytes = file_bytes - 8 - n;
    auto span_ok = [data_bytes](const StTensor& t) {
        return t.begin <= t.end && (uint64_t) t.end <= data_bytes;
    };
    auto describe = [](const StTensor& t) {
        std::string s = t.dtype + " [";
        for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? "," : "") + std::to_string(t.shape[i]);
        return s + "]";
    };

    // The base: exactly one tensor family may carry the n-gram metadata (open_exl3 would take the last
    // .head_bias it sees; an ambiguous file must not be certified by a manifest).
    std::string prefix;
    for (const auto& kv : tensors) {
        if (!ends_with(kv.first, ".head_bias")) continue;
        if (!prefix.empty())
            return fail(out, "more than one n-gram base (" + prefix + ".head_bias, " + kv.first + ")"), out;
        prefix = kv.first.substr(0, kv.first.size() - 10);
    }
    if (prefix.empty()) return fail(out, "no .head_bias tensor"), out;

    const auto hb_it = tensors.find(prefix + ".head_bias");
    const StTensor& hb = hb_it->second;
    if (hb.dtype != "F16" || hb.shape.size() != 2 || hb.shape[0] != kExl3NgramHeads ||
        hb.shape[1] != kExl3NgramHeadDim)
        return fail(out, "head_bias is " + describe(hb) + ", expected F16 [16,160]"), out;
    if (!span_ok(hb) || hb.nbytes() != (size_t) kExl3NgramHeads * kExl3NgramHeadDim * 2)
        return fail(out, "head_bias span is not a full 16x160 F16 tensor inside the file"), out;

    const auto ho_it = tensors.find(prefix + ".head_offsets");
    if (ho_it == tensors.end())
        return fail(out, "no " + prefix + ".head_offsets tensor"), out;
    const StTensor& ho = ho_it->second;
    if (ho.dtype != "I64" || ho.shape.size() != 1 || ho.shape[0] != kExl3NgramHeads)
        return fail(out, "head_offsets is " + describe(ho) + ", expected I64 [16]"), out;
    if (!span_ok(ho) || ho.nbytes() != (size_t) kExl3NgramHeads * 8)
        return fail(out, "head_offsets span is not a full I64 [16] tensor inside the file"), out;

    // The ring: shard_N.trellis when the table is sharded, otherwise one trellis (open_exl3's order).
    std::vector<const StTensor*> shards;
    for (const auto& kv : tensors)
        if (kv.first.rfind(prefix + ".shard_", 0) == 0 && ends_with(kv.first, ".trellis"))
            shards.push_back(&kv.second);
    if (shards.empty()) {
        const auto single = tensors.find(prefix + ".trellis");
        if (single != tensors.end()) shards.push_back(&single->second);
    }
    if (shards.empty()) return fail(out, "no " + prefix + ".trellis or .shard_N.trellis tensor"), out;

    int words = -1;
    uint64_t rows = 0;
    for (const StTensor* t : shards) {
        if (t->dtype != "I16" || t->shape.size() != 2)
            return fail(out, t->name + " is " + describe(*t) + ", expected a rank-2 I16 trellis"), out;
        if (t->shape[1] < 2 || t->shape[1] > (int64_t) (1 << 20))
            return fail(out, t->name + " ring width " + std::to_string(t->shape[1]) + " is out of range"), out;
        const int w = (int) t->shape[1];
        if (words < 0) words = w;
        if (w != words) return fail(out, "ring shards differ in width (" + t->name + ")"), out;
        if (t->shape[0] < 0) return fail(out, t->name + " has a negative row count"), out;
        if (rows > UINT64_MAX - (uint64_t) t->shape[0])
            return fail(out, "the trellis row count overflows"), out;
        if (!span_ok(*t)) return fail(out, t->name + " data span runs outside the file"), out;
        rows += (uint64_t) t->shape[0];
    }
    if (words >= 2 && rows > UINT64_MAX / ((uint64_t) words * 2))
        return fail(out, "the trellis byte count overflows"), out;
    if (words < 2 || (words - 1) * 16 % kExl3NgramHeadDim != 0)
        return fail(out, "ring width " + std::to_string(words) + " is not a whole number of " +
                             std::to_string(kExl3NgramHeadDim) + "-value rows"), out;
    const int bits = (words - 1) * 16 / kExl3NgramHeadDim;
    if (bits != kExl3NgramBits)
        return fail(out, "ring width " + std::to_string(words) + " gives K=" + std::to_string(bits) +
                             ", expected K=6"), out;
    if (rows == 0) return fail(out, "the trellis has no rows"), out;

    const uint64_t want = rows * (uint64_t) words * 2;
    uint64_t got = 0;
    for (const StTensor* t : shards) got += (uint64_t) t->nbytes();
    if (got != want)
        return fail(out, "trellis holds " + num(got) + " B, expected " + num(want) + " B for " +
                             num(rows) + "x" + std::to_string(words) + " I16"), out;

    out.ok = true;
    out.rows = rows;
    out.bits = bits;
    out.shards = (int) shards.size();
    return out;
}

}  // namespace strata
