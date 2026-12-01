// src/kernels/ple_iq4nl_dequant_test.cpp - STRATA_PLE_COMPACT: ple_iq4nl_dequant (raw IQ4_NL PLE rows to floats on the
// device) against iq4nl_dequant_row (the host decode the prompt path used before), bit for bit.  Synthetic bytes, no model.
//
//   - every one of the 65,536 fp16 scale patterns (infinities and NaNs included: those are compared as "both NaN") in
//     every block position, with random codes;
//   - rows of random bytes;
//   - the row the table gives for an index past its end (scale 0, code 8 in every nibble: +0.0f, what PleTable::read_row
//     writes for such a row);
//   - an odd row count (not a multiple of the 256-thread block).
// Exit 77 without a CUDA device.
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace strata::kernels;

/// EVERY CUDA CALL IS CHECKED, on the project's existing convention (`ck` in ple_parity.cpp): the API reports
/// failure through its return value, and a discarded one lets the test pass on data the device never wrote -
/// a failed D2H copy leaves the zero-initialized `got` in place, and the out-of-table row (+0.0f) then compares
/// equal with no device data at all.  Returns 1 instead of exiting so the three cases still report independently.
int ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        // Consume the API's sticky copy of this error.  cudaGetLastError() reports the last error ANY call set,
        // so leaving it set would make the next check - the launch - blame itself for this one, and would even
        // fail the next case that runs cleanly.
        (void) cudaGetLastError();
        std::printf("  *** CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

/// Both device buffers are released on EVERY return: an error path that leaks is the same defect at a smaller
/// scale.  The destructor's frees are best-effort on a run that has already failed; the normal path frees
/// explicitly through ck() first, so a failing cudaFree is reported rather than swallowed, and then nulls the
/// pointer - which this destructor reads as "already released".
struct DeviceBuffers {
    float* dout = nullptr;
    uint8_t* draw = nullptr;
    ~DeviceBuffers() {
        if (dout) (void) cudaFree(dout);
        if (draw) (void) cudaFree(draw);
    }
};

int check(const std::vector<uint8_t>& raw, int64_t rows, const char* what) {
    DeviceBuffers buf;
    const size_t out_bytes = (size_t) rows * PLE_HEAD_DIM * 4;
    int bad = 0;
    float* dout = nullptr;
    uint8_t* draw = nullptr;
    bad += ck(cudaMalloc((void**) &dout, out_bytes), "cudaMalloc (dequant output)");
    if (!bad) {
        buf.dout = dout;   // owned from here on: every return below releases it
        bad += ck(cudaMalloc((void**) &draw, raw.size()), "cudaMalloc (raw rows)");
        if (!bad) buf.draw = draw;
    }
    if (!bad) bad += ck(cudaMemcpy(buf.draw, raw.data(), raw.size(), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    if (bad) { std::printf("CUDA setup failed for %s\n", what); return 1; }
    bad += ck(cudaMemset(buf.dout, 0xff, out_bytes), "cudaMemset canary");
    ple_iq4nl_dequant(buf.draw, rows, buf.dout, nullptr);
    // the launch is void in the API, so a kernel that never ran is only visible in the last error
    bad += ck(cudaGetLastError(), "ple_iq4nl_dequant launch");
    bad += ck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    if (bad) return 1;   // do not read a buffer the device never wrote
    std::vector<float> got((size_t) rows * PLE_HEAD_DIM), want(got.size());
    bad += ck(cudaMemcpy(got.data(), buf.dout, got.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    if (bad) return 1;   // `got` holds no device data: comparing it would be the false pass this checks for
    for (int64_t r = 0; r < rows; ++r) iq4nl_dequant_row(raw.data() + (size_t) r * PLE_ROW_BYTES, want.data() + (size_t) r * PLE_HEAD_DIM);
    long long diff = 0, first = -1;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (std::isnan(got[i]) && std::isnan(want[i])) continue;   // a NaN scale: any payload is a NaN
        if (a != b) { if (first < 0) first = (long long) i; ++diff; }
    }
    std::printf("  %-52s %lld rows: %s\n", what, (long long) rows, diff ? "*** DIFFERS ***" : "bitwise equal");
    if (diff) std::printf("      %lld values differ, first at %lld\n", diff, first);
    bad += ck(cudaFree(buf.dout), "cudaFree (dequant output)");
    buf.dout = nullptr;   // released (or reported): the destructor must not try again
    bad += ck(cudaFree(buf.draw), "cudaFree (raw rows)");
    buf.draw = nullptr;
    return (diff || bad) ? 1 : 0;
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no CUDA device (skipped)\n"); return 77; }
    int bad = 0;
    std::mt19937 rng(20261026u);
    {   // all fp16 patterns: 65,536 scales over 5 blocks a row = 13,108 rows (the last row pads with 0)
        const int64_t rows = (65536 + 4) / 5;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        uint32_t d = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b, ++d) {
                const uint16_t h = (uint16_t) (d & 0xffff);
                std::memcpy(&raw[(size_t) r * PLE_ROW_BYTES + (size_t) b * 18], &h, 2);
            }
        bad += check(raw, rows, "every fp16 scale pattern, random codes");
    }
    {   // random rows
        const int64_t rows = 4096 + 37;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        bad += check(raw, rows, "random bytes (odd row count)");
    }
    {   // the out-of-table row of PleTable::gather_raw_iq4nl
        const int64_t rows = 16;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES);
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                uint8_t* blk = &raw[(size_t) r * PLE_ROW_BYTES + (size_t) b * 18];
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0x88, 16);
            }
        bad += check(raw, rows, "out-of-table row (scale 0, code 8)");
        // and it is +0.0f, not -0.0f, on both sides
        std::vector<float> want(PLE_HEAD_DIM);
        iq4nl_dequant_row(raw.data(), want.data());
        for (float v : want) {
            uint32_t a;
            std::memcpy(&a, &v, 4);
            if (a != 0) { std::printf("  *** the out-of-table row does not decode to +0.0f\n"); ++bad; break; }
        }
    }
    std::printf("ple_iq4nl_dequant_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
