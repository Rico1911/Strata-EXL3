// tests/exl3_ngram_probe_test.cpp - the EXL3 manifest's NG6 gate must bound the safetensors header
// length before allocating, validate the header structurally, and refuse a pack whose K6 n-gram table
// is missing or malformed.
//
// Finding R01-fc7c3d3cb149c4e1#3: exl3_manifest read the 8-byte header length straight out of
// ngram_embedding.safetensors, built std::string hdr(n, '\0') and searched two literal substrings for
// K=6, before comparing n with the file size or any bound.  The legacy block below is the pre-change
// code verbatim (assignment commit 0c8fd460 0c8fd46, engine/src/artifact/exl3_manifest.cpp:118-129).
// It has no failure path: a missing file, a truncated header or a K=5 table only print a line and the
// tool went on to write the manifest and print PASS, while n = 0xFFFFFFFFFFFFFFFF aborts the process
// with an uncaught std::length_error before any diagnostic is flushed.
//
// Synthetic safetensors fixtures, CPU only, no model.  The valid table is the real NG6 geometry
// (head_bias F16 [16,160], trellis I16 [rows,61] -> K = (61-1)*16/160 = 6); each corrupt case changes
// exactly one property.  Every rejection is checked by keyword so the test would fail if the probe
// merely crashed or rejected for the wrong reason.
#include "strata/artifact/exl3_ngram_probe.hpp"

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

namespace {

int g_fails = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_fails;
}

void put_u64(std::string& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((char) ((v >> (8 * i)) & 0xFF));
}

// The pre-change NG6 block of engine/src/artifact/exl3_manifest.cpp, verbatim (lines 118-129 at
// 0c8fd4602aebc51fc9833340adebd1168fc71996).  The trailing `return true` is the control flow that
// followed it: nothing in the block could stop the tool, so reaching the closing brace is reaching
// "EXL3 manifest: PASS".  Return value: true = control still reaches PASS.
bool legacy_ng6_block(const std::string& dir) {
    {
        const std::string ng = dir + "/ngram_embedding.safetensors";
        std::ifstream in(ng, std::ios::binary);
        if (!in) { std::printf("  legacy: NG6: MISSING ngram_embedding.safetensors\n"); }
        else {
            uint64_t n = 0; in.read((char*)&n, 8);
            std::string hdr(n, '\0'); in.read(&hdr[0], n);
            const bool k6 = hdr.find("\"K\": \"6\"") != std::string::npos || hdr.find("\"K\":\"6\"") != std::string::npos;
            std::printf("  legacy: NG6: ngram_embedding.safetensors header=%llu B, K6=%s\n",
                        (unsigned long long)n, k6 ? "yes" : "NO");
        }
    }
    return true;
}

std::string json_header(int words, uint64_t rows, const char* k_marker, const char* hb_dtype = "F16",
                        int hb_rows = 16, int hb_dim = 160, bool with_ho = true, bool with_tr = true,
                        long long tr_delta = 0) {
    const size_t hb_elem = std::strcmp(hb_dtype, "F16") == 0 ? 2 : 4;
    const size_t hb_bytes = (size_t) hb_rows * (size_t) hb_dim * hb_elem;
    const size_t ho_bytes = (size_t) kExl3NgramHeads * 8;
    const size_t tr_off = hb_bytes + (with_ho ? ho_bytes : 0);
    const long long tr_bytes = (long long) (rows * (uint64_t) words * 2) + tr_delta;
    std::ostringstream s;
    s << "{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"version\":\"1\",\"K\":\"" << k_marker
      << "\",\"codebook\":\"mul1\",\"row_dim\":\"160\",\"rows\":\"" << rows << "\"},"
      << "\"ngram.head_bias\":{\"dtype\":\"" << hb_dtype << "\",\"shape\":[" << hb_rows << ","
      << hb_dim << "],\"data_offsets\":[0," << hb_bytes << "]}";
    if (with_ho)
        s << ",\"ngram.head_offsets\":{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[" << hb_bytes
          << "," << hb_bytes + ho_bytes << "]}";
    if (with_tr)
        s << ",\"ngram.trellis\":{\"dtype\":\"I16\",\"shape\":[" << rows << "," << words
          << "],\"data_offsets\":[" << tr_off << "," << (long long) tr_off + tr_bytes << "]}";
    s << "}";
    return s.str();
}

void write_fixture(const fs::path& path, const std::string& json, size_t data_bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path.string());
    std::string raw;
    put_u64(raw, (uint64_t) json.size());
    raw += json;
    raw.append(data_bytes, '\0');
    f.write(raw.data(), (std::streamsize) raw.size());
    if (!f) throw std::runtime_error("short write " + path.string());
}

void write_raw(const fs::path& path, const std::string& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path.string());
    f.write(bytes.data(), (std::streamsize) bytes.size());
    if (!f) throw std::runtime_error("short write " + path.string());
}

}  // namespace

int main(int argc, char** argv) {
    fs::path root;
    bool owned_root = false;
    if (argc > 1) {
        root = fs::u8path(argv[1]);
        fs::create_directories(root);
    } else {
        const auto stamp = (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
        root = fs::temp_directory_path() / ("strata_exl3_ng6_" + std::to_string(stamp));
        owned_root = true;
    }

    try {
        auto case_dir = [&](const char* name) { return root / name; };
        auto write_case = [&](const char* name, const std::string& json, size_t data_bytes) {
            const fs::path d = case_dir(name);
            fs::create_directories(d);
            write_fixture(d / "ngram_embedding.safetensors", json, data_bytes);
            return d;
        };

        // Geometry of the fixture: 1000 rows x 61 I16 words = K6, data 122,000 B after a 5,248 B header.
        const fs::path valid = write_case("valid", json_header(61, 1000, "6"), 127248);

        // Sharded table: 600 + 400 rows, one width.
        {
            std::ostringstream s;
            s << "{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"version\":\"1\",\"K\":\"6\","
                 "\"codebook\":\"mul1\",\"row_dim\":\"160\",\"rows\":\"1000\"},"
                 "\"ngram.head_bias\":{\"dtype\":\"F16\",\"shape\":[16,160],\"data_offsets\":[0,5120]},"
                 "\"ngram.head_offsets\":{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[5120,5248]},"
                 "\"ngram.shard_0.trellis\":{\"dtype\":\"I16\",\"shape\":[600,61],\"data_offsets\":[5248,78448]},"
                 "\"ngram.shard_1.trellis\":{\"dtype\":\"I16\",\"shape\":[400,61],\"data_offsets\":[78448,127248]}}";
            write_case("sharded", s.str(), 127248);
        }

        auto raw_path = [&](const char* name) {
            const fs::path d = case_dir(name);
            fs::create_directories(d);
            return d / "ngram_embedding.safetensors";
        };
        {
            std::string raw;
            put_u64(raw, 4096);
            write_raw(raw_path("trunc4096"), raw);
        }
        {
            std::string raw;
            put_u64(raw, 0xFFFFFFFFFFFFFFFFull);
            write_raw(raw_path("huge"), raw);
        }
        {
            std::string raw;
            put_u64(raw, 300ull * 1024 * 1024);
            write_raw(raw_path("over300m"), raw);
        }
        {
            std::string raw;
            put_u64(raw, 0);
            write_raw(raw_path("empty"), raw);
        }
        {
            std::string raw;
            put_u64(raw, 4);
            raw += "abcd";
            write_raw(raw_path("four"), raw);
        }
        write_raw(raw_path("short4"), std::string("abcd"));
        {
            std::string raw;
            const std::string bad = "{not a safetensors header";
            put_u64(raw, (uint64_t) bad.size());
            raw += bad;
            write_raw(raw_path("malformed"), raw);
        }

        write_case("k5", json_header(51, 1000, "5"), 107248);
        write_case("hb_dtype", json_header(61, 1000, "6", "F32"), 132368);
        write_case("hb_shape", json_header(61, 1000, "6", "F16", 8), 124688);
        write_case("trellis_bytes", json_header(61, 1000, "6", "F16", 16, 160, true, true, -2), 127248);
        write_case("span_outside", json_header(61, 1000, "6", "F16", 16, 160, true, true, 4096), 127248);
        write_case("no_head_offsets", json_header(61, 1000, "6", "F16", 16, 160, false), 127120);
        write_case("no_trellis", json_header(61, 1000, "6", "F16", 16, 160, true, false), 5248);
        write_case("zero_rows", json_header(61, 0, "6"), 5248);
        write_case("odd_width", json_header(60, 1000, "6"), 125248);
        {
            // A second, complete n-gram base: open_exl3 would silently take the last .head_bias.
            std::ostringstream s;
            s << "{\"__metadata__\":{\"format\":\"exl3_ngram_trellis\",\"version\":\"1\",\"K\":\"6\","
                 "\"codebook\":\"mul1\",\"row_dim\":\"160\",\"rows\":\"1000\"},"
                 "\"ngram.head_bias\":{\"dtype\":\"F16\",\"shape\":[16,160],\"data_offsets\":[0,5120]},"
                 "\"ngram.head_offsets\":{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[5120,5248]},"
                 "\"ngram.trellis\":{\"dtype\":\"I16\",\"shape\":[1000,61],\"data_offsets\":[5248,127248]},"
                 "\"other.head_bias\":{\"dtype\":\"F16\",\"shape\":[16,160],\"data_offsets\":[127248,132368]},"
                 "\"other.trellis\":{\"dtype\":\"I16\",\"shape\":[1000,61],\"data_offsets\":[132368,254368]}}";
            write_case("two_bases", s.str(), 254368);
        }
        fs::create_directories(case_dir("missing"));

        struct Expect {
            const char* name;
            const char* must;          // nullptr: the probe must accept
            uint64_t rows;             // when accepted
            int shards;                // when accepted
        };
        const Expect expects[] = {
            {"valid", nullptr, 1000, 1},
            {"sharded", nullptr, 1000, 2},
            {"trunc4096", "exceeds the file's 0 B of header space", 0, 0},
            {"huge", "exceeds the 268435456 B (256 MiB) bound", 0, 0},
            {"over300m", "exceeds the 268435456 B (256 MiB) bound", 0, 0},
            {"empty", "header length is 0", 0, 0},
            {"four", "header JSON", 0, 0},
            {"short4", "smaller than the 8-byte", 0, 0},
            {"malformed", "header JSON", 0, 0},
            {"k5", "gives K=5, expected K=6", 0, 0},
            {"hb_dtype", "expected F16 [16,160]", 0, 0},
            {"hb_shape", "expected F16 [16,160]", 0, 0},
            {"trellis_bytes", "trellis holds", 0, 0},
            {"span_outside", "data span runs outside the file", 0, 0},
            {"two_bases", "more than one n-gram base", 0, 0},
            {"no_head_offsets", "no ngram.head_offsets tensor", 0, 0},
            {"no_trellis", "no ngram.trellis", 0, 0},
            {"zero_rows", "no rows", 0, 0},
            {"odd_width", "not a whole number of 160-value rows", 0, 0},
            {"missing", "cannot open", 0, 0},
        };

        for (const Expect& e : expects) {
            const Exl3NgramProbe r = exl3_probe_ng6_table((case_dir(e.name) / "ngram_embedding.safetensors").string());
            if (e.must == nullptr) {
                check(r.ok, std::string(e.name) + ": probe accepts");
                check(r.ok && r.rows == e.rows && r.bits == 6 && r.shards == e.shards,
                      std::string(e.name) + ": rows=" + std::to_string(r.rows) + " K=" + std::to_string(r.bits) +
                          " shards=" + std::to_string(r.shards));
                check(r.ok && r.header_bytes > 0, std::string(e.name) + ": header length reported");
            } else {
                check(!r.ok, std::string(e.name) + ": probe REJECTS");
                check(!r.ok && r.error.find(e.must) != std::string::npos,
                      std::string(e.name) + ": error contains '" + e.must + "' (" + r.error + ")");
            }
        }

        // Discriminating control: the same fixtures through the pre-change block.  The block cannot
        // fail, so each case below reaches the PASS path; huge dies before printing anything.
        std::printf("legacy control (pre-change block, verbatim):\n");
        check(legacy_ng6_block(valid.string()), "legacy: valid table reaches PASS (K6 substring present)");
        for (const char* name : {"trunc4096", "over300m", "empty", "four", "malformed", "k5", "hb_dtype",
                                 "hb_shape", "trellis_bytes", "span_outside", "two_bases",
                                 "no_head_offsets", "no_trellis", "zero_rows", "odd_width", "missing"}) {
            const fs::path d = case_dir(name);
            const Exl3NgramProbe r = exl3_probe_ng6_table((d / "ngram_embedding.safetensors").string());
            check(!r.ok, std::string(name) + ": the probe rejects the same file");
            if (std::strcmp(name, "over300m") == 0) {
                // The legacy block allocated the full 300 MiB header first; skip re-running it here so
                // the test itself stays small.  (phase2_legacy_repro.log records the real 300 MiB run.)
                continue;
            }
            check(legacy_ng6_block(d.string()),
                  std::string(name) + ": legacy block still reaches PASS (fail-open)");
        }
        bool huge_threw = false;
        std::string huge_what;
        try {
            (void) legacy_ng6_block(case_dir("huge").string());
        } catch (const std::exception& e) {
            huge_threw = true;
            huge_what = e.what();
        }
        check(huge_threw, "legacy: n=0xFFFFFFFFFFFFFFFF threw out of the block: " + huge_what);
        std::printf("legacy: the pre-change block aborts on the huge header and PASSes every other corrupt case\n");
    } catch (const std::exception& e) {
        std::printf("FAIL setup: %s\n", e.what());
        ++g_fails;
    }

    if (owned_root) {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    std::printf("EXL3 NG6 header probe: %s (%d failed checks)\n", g_fails ? "FAIL" : "PASS", g_fails);
    return g_fails ? 1 : 0;
}
