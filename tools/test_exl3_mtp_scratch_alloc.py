#!/usr/bin/env python3
"""Fault-inject the exact MTP scratch allocation method, without forcing GPU OOM.

Usage: python tools/test_exl3_mtp_scratch_alloc.py --cxx <clang++> [--source <mtp.cpp>]
Requires an ordinary C++17 compiler and its normal host SDK environment.
"""
import argparse
import pathlib
import subprocess
import tempfile

PRELUDE = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
constexpr int cudaSuccess = 0;
static int alloc_calls = 0, fail_alloc = 0, free_calls = 0, fail_free = 0;
static std::set<void*> live;
void check(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
int cudaMalloc(void** out, uint64_t bytes) {
    ++alloc_calls;
    if (alloc_calls == fail_alloc) return 1;
    check(bytes > 0, "invalid size");
    *out = new char[1];
    live.insert(*out);
    return cudaSuccess;
}
int cudaFree(void* p) {
    if (++free_calls == fail_free) return 1;
    check(live.erase(p) == 1, "double free or unowned pointer");
    delete[] static_cast<char*>(p);
    return cudaSuccess;
}
struct ModelGeometry {
    int64_t n_embd = 256, hc = 4, n_head = 4, head_dim = 64, n_vocab = 1024, n_ff = 128;
};
namespace strata::core {
struct Exl3ExpertDesc { struct Mat { int ki = 0, nj = 0; } gate, up, down; };
}
namespace strata::kernels {
uint64_t exl3_moe_grouped_scratch_bytes(const core::Exl3ExpertDesc&, int) { return 1024; }
uint64_t exl3_moe_scratch_bytes(const core::Exl3ExpertDesc&, int) { return 2048; }
}
struct MtpDrafter {
    std::vector<void*> x3_allocs_;
    float *x3_xh_ = nullptr, *x3_z_ = nullptr;
    void *x3_moe_ = nullptr, *x3_sh_ = nullptr;
    strata::core::Exl3ExpertDesc x3_desc_;
    uint64_t vram_ = 123;
    bool alloc_exl3_scratch(const ModelGeometry&, int, int64_t, std::string&);
    ~MtpDrafter() { for (void* p : x3_allocs_) if (p) cudaFree(p); }
};
'''
MAIN = r'''
int main() {
    try {
        ModelGeometry g;
        for (int fail = 1; fail <= 4; ++fail) {
            {
                MtpDrafter d;
                alloc_calls = free_calls = fail_alloc = fail_free = 0;
                void* existing = nullptr;
                check(cudaMalloc(&existing, 1) == cudaSuccess, "setup");
                d.x3_allocs_.push_back(existing);
                alloc_calls = 0;
                fail_alloc = fail;
                std::string err;
                check(!d.alloc_exl3_scratch(g, 2, 10, err), "failure accepted");
                check(!err.empty(), "missing error");
                check(live.size() == 1 && live.count(existing) == 1, "partial allocation leaked");
                check(d.x3_allocs_.size() == 1 && d.x3_allocs_[0] == existing, "existing ownership corrupted");
                check(!d.x3_xh_ && !d.x3_z_ && !d.x3_moe_ && !d.x3_sh_, "published partial buffers");
                check(d.vram_ == 123, "VRAM accounting changed on failure");
                fail_alloc = 0;
                check(d.alloc_exl3_scratch(g, 2, 10, err), "retry failed");
                check(live.size() == 5 && d.x3_allocs_.size() == 5, "retry ownership");
                check(d.x3_xh_ && d.x3_z_ && d.x3_moe_ && d.x3_sh_, "missing successful buffers");
                check(d.vram_ == 123 + 8192 + 8192 + 1024 + 2048, "success VRAM accounting");
            }
            check(live.empty(), "destruction leaked");
            std::printf("PASS allocation failure %d + retry\n", fail);
        }
        {
            MtpDrafter d;
            alloc_calls = free_calls = 0;
            fail_alloc = 4;
            fail_free = 2;
            std::string err;
            check(!d.alloc_exl3_scratch(g, 2, 10, err), "failure accepted");
            check(live.size() == 1 && d.x3_allocs_.size() == 1, "failed free lost ownership");
            check(live.count(d.x3_allocs_[0]) == 1, "wrong retained pointer");
            fail_free = 0;
        }
        check(live.empty(), "failed free not retried on destruction");
        std::puts("PASS cleanup failure retains ownership");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
'''
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cxx", required=True)
    p.add_argument("--source", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1] / "engine/src/core/mtp.cpp")
    args = p.parse_args()
    source = args.source.read_text(encoding="utf-8")
    first = source.index("bool MtpDrafter::alloc_exl3_scratch(")
    last = source.index("\n// The EXL3 draft head's subset", first)
    with tempfile.TemporaryDirectory(prefix="exl3-mtp-alloc-") as d:
        d = pathlib.Path(d)
        cpp, exe = d/"test.cpp", d/"test.exe"
        cpp.write_text(PRELUDE + source[first:last] + MAIN, encoding="utf-8")
        subprocess.run([args.cxx, "-std=c++17", "-O0", str(cpp), "-o", str(exe)], check=True)
        return subprocess.run([str(exe)]).returncode
if __name__ == "__main__":
    raise SystemExit(main())
