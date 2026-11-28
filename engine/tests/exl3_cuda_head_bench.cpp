// tests/exl3_cuda_head_bench.cpp - the output head (lm_head, K6, 248320 x 2560) on the NVIDIA card through
// sce_dense_put / sce_dense_argmax: argmax parity against the CPU folded GEMV for a few rows, and the call time for
// 1..5 rows (the verify window's T).  P8 measurement before any engine integration.
#include "strata/artifact/exl3_model.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include <windows.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
template <class T> T sym(HMODULE m, const char* n) { auto p = GetProcAddress(m, n); if (!p) throw std::runtime_error(n); return reinterpret_cast<T>(p); }
typedef void* (*open_fn)(int, const void*, int, int, int, char*, int);
typedef void (*close_fn)(void*);
typedef int (*put_fn)(void*, int, int, int, int, const void*, const uint16_t*, const uint16_t*, int);
typedef int (*arg_fn)(void*, int, int, const float*, int32_t*, float*, double*);
#include "strata/cuda_experts/cuda_experts_abi.h"
static uint16_t f2h(float x) { _Float16 h = (_Float16) x; uint16_t b; std::memcpy(&b, &h, 2); return b; }
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    HMODULE dll = LoadLibraryA(argv[1]);
    if (!dll) { std::printf("LoadLibrary failed\n"); return 1; }
    auto open = sym<sce_open_fn>(dll, "sce_open");
    auto close = sym<sce_close_fn>(dll, "sce_close");
    auto put = sym<put_fn>(dll, "sce_dense_put");
    auto argmax = sym<arg_fn>(dll, "sce_dense_argmax");
    auto info = sym<sce_device_info_fn>(dll, "sce_device_info");
    auto memory = [&](const char* label) { uint64_t f=0,t=0; char name[256]={}; if (info(0,name,sizeof name,&f,&t)) std::printf("MEM %s free=%llu total=%llu\n",label,(unsigned long long)f,(unsigned long long)t); };
    strata::Exl3Model model(argv[2]);
    const strata::Exl3Linear L = model.linear("lm_head");
    std::printf("lm_head %dx%d K%d cb%d\n", L.in(), L.out(), L.bits, L.cb);
    // a minimal expert descriptor only to open a handle (one slot)
    SceDesc sd{}; sd.H = 2560; sd.FF = 640; sd.cb = 2; sd.blob_bytes = 2478080;
    for (int i = 0; i < 3; ++i) { sd.bits[i] = 4; }
    sd.tr[0] = 0; sd.tr[1] = 819200; sd.tr[2] = 1638400; sd.su[0] = 2457600; sd.su[1] = 2462720; sd.su[2] = 2467840; sd.sv[0] = 2469120; sd.sv[1] = 2470400; sd.sv[2] = 2471680;
    char err[512] = {};
    memory("before_open");
    void* h = open(0, &sd, 1, 8, 8, err, sizeof err);
    if (!h) { std::printf("open failed: %s\n", err); return 1; }
    if (!put(h, 0, L.ki, L.nj, L.bits, L.trellis, L.suh, L.svh, 8)) { std::printf("dense_put failed\n"); return 1; }
    const int in = L.in(), out = L.out();
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) 8 * in);
    for (auto& v : x) v = nd(rng);
    // parity: argmax of rows 0..2 against the CPU folded GEMV (fp16 input, f32 math)
    int32_t arg[8]; float mx[8]; double ms = 0;
    if (!argmax(h, 0, 3, x.data(), arg, mx, &ms)) { std::printf("argmax failed\n"); return 1; }
    int ok = 1;
    std::vector<uint16_t> x16(in); std::vector<float> y(out);
    for (int r = 0; r < 3; ++r) {
        for (int i = 0; i < in; ++i) x16[i] = f2h(x[(size_t) r * in + i]);
        strata::kernels::cpu::exl3_folded_gemv(L.trellis, L.ki, L.nj, L.bits, (strata::kernels::cpu::Exl3Codebook) L.cb, L.suh, L.svh,
                                              x16.data(), 1, y.data(), L.frac);
        int bi = 0; for (int i = 1; i < out; ++i) if (y[i] > y[bi]) bi = i;
        const double rel = std::fabs(y[bi] - mx[r]) / std::max(1e-6, (double) std::fabs(y[bi]));
        std::printf("row %d: card argmax %d (%.5f), CPU %d (%.5f), rel %.2e\n", r, arg[r], mx[r], bi, y[bi], rel);
        if (arg[r] != bi && std::fabs(y[arg[r]] - y[bi]) > 1e-4 * std::fabs(y[bi])) ok = 0;
    }
    // Same-weight replacement and independent engine ownership on the actual GPU.
    int32_t reference_arg[3]; float reference_mx[3];
    std::memcpy(reference_arg, arg, sizeof reference_arg);
    std::memcpy(reference_mx, mx, sizeof reference_mx);
    auto unchanged = [&]() {
        return argmax(h,0,3,x.data(),arg,mx,nullptr) &&
               !std::memcmp(arg,reference_arg,sizeof reference_arg) &&
               !std::memcmp(mx,reference_mx,sizeof reference_mx);
    };
    memory("first_upload");
    for (int rep=0;rep<3;++rep)
        if (!put(h,0,L.ki,L.nj,L.bits,L.trellis,L.suh,L.svh,8) || !unchanged()) {
            std::printf("reupload FAIL\n"); return 1;
        }
    memory("three_replacements");
    if (put(h,0,L.ki,L.nj,L.bits,nullptr,L.suh,L.svh,8) || !unchanged()) {
        std::printf("invalid replacement FAIL\n"); return 1;
    }
    void* h2=open(0,&sd,1,8,8,err,sizeof err);
    if (!h2 || argmax(h2,0,3,x.data(),arg,mx,nullptr) ||
        !put(h2,0,L.ki,L.nj,L.bits,L.trellis,L.suh,L.svh,8) ||
        !argmax(h2,0,3,x.data(),arg,mx,nullptr) ||
        std::memcmp(arg,reference_arg,sizeof reference_arg) ||
        std::memcmp(mx,reference_mx,sizeof reference_mx)) {
        std::printf("independent owner FAIL\n"); return 1;
    }
    close(h2);
    if (!unchanged()) { std::printf("other owner close FAIL\n"); return 1; }
    std::printf("DENSE_LIFECYCLE PASS\n");
    for (int rows = 1; rows <= 5; ++rows) {
        for (int w = 0; w < 20; ++w) argmax(h, 0, rows, x.data(), arg, mx, &ms);
        double sum_ms = 0, sum_wall = 0;
        const int reps = 30;
        for (int w = 0; w < reps; ++w) {
            const auto t0 = std::chrono::steady_clock::now();
            argmax(h, 0, rows, x.data(), arg, mx, &ms);
            sum_wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            sum_ms += ms;
        }
        std::printf("head on the card: %d rows %.3f ms (card span), %.3f ms wall\n", rows, sum_ms / reps, sum_wall / reps);
    }
    close(h);
    memory("after_close");
    std::printf("EXL3 CUDA head: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
