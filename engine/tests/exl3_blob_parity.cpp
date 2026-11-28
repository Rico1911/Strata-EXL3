// tests/exl3_blob_parity.cpp - Gate 2 groundwork: the index-only EXL3 blob reader (pread of the nine
// planes from their shard file ranges) delivers BYTE-IDENTICAL canonical blobs to the mmap path, and
// the FFN computed from them is identical.  Proves the lossless index-only data source the existing
// FileExpertSource EXL3 extension delegates to.  CPU only, real model.  EXL3-PORT-GUIDE.md §2.B.
#include "strata/artifact/exl3_blob_source.hpp"
#include "strata/kernels/cpu/exl3_expert.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata;
using namespace strata::core;
using namespace strata::kernels::cpu;

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: exl3_blob_parity <model-dir>\n"); return 2; }
    Exl3BlobReader rd(argv[1]);
    if (!rd.ok()) { std::printf("FAIL: reader layout\n"); return 1; }
    std::printf("canonical blob = %llu B\n", (unsigned long long)rd.blob_bytes());
    if (rd.blob_bytes() != 2476800) { std::printf("FAIL: blob size\n"); return 1; }

    const int layers[] = {0, 1, 11, 23, 35, 47};
    const int experts[] = {0, 7, 255, 511};
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int H = 2560;
    int fail = 0, n = 0;
    std::vector<uint8_t> a(rd.blob_bytes()), b(rd.blob_bytes());
    for (int l : layers) for (int e : experts) {
        if (!rd.copy_blob(l, e, a.data())) { std::printf("FAIL pread L%d E%d\n", l, e); fail = 1; continue; }
        if (!rd.copy_blob_mapped(l, e, b.data())) { std::printf("FAIL mmap L%d E%d\n", l, e); fail = 1; continue; }
        if (std::memcmp(a.data(), b.data(), a.size()) != 0) {
            std::printf("FAIL byte-identity L%d E%d\n", l, e); fail = 1; continue;
        }
        // FFN from the pread blob vs the mmap blob must be bit-identical (same bytes).
        int nt = 2;
        std::vector<float> x((size_t)nt * H), ya((size_t)nt * H), yb((size_t)nt * H);
        for (auto& v : x) v = dist(rng);
        exl3_expert_ffn(rd.desc(), a.data(), x.data(), nt, ya.data());
        exl3_expert_ffn(rd.desc(), b.data(), x.data(), nt, yb.data());
        if (std::memcmp(ya.data(), yb.data(), ya.size() * sizeof(float)) != 0) {
            std::printf("FAIL FFN-identity L%d E%d\n", l, e); fail = 1;
        }
        ++n;
    }
    std::printf("blob probes=%d (pread == mmap byte-identical, FFN identical)\n", n);
    std::printf("EXL3 index-only blob source: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}