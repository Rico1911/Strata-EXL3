// tests/exl3_cuda_prefill_parity.cpp - the NVIDIA prompt-path expert kernels (sce_pf_*) against the CPU expert FFN on
// real routed-expert blobs.  Same contract and threshold as the AMD prompt kernels (fp16 activations): worst rel <= 5e-3.
// argv[1]: strata_cuda_experts.dll (direct) or strata_cuda_proxy.dll (through the isolated worker, the engine's path).
#include "strata/artifact/exl3_blob_source.hpp"
#include "strata/kernels/cpu/exl3_expert.hpp"
#include "strata/cuda_experts/cuda_experts_abi.h"
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>
template <class T> T sym(HMODULE m, const char* n) { auto p = GetProcAddress(m, n); if (!p) throw std::runtime_error(n); return reinterpret_cast<T>(p); }
static uint16_t f2h(float x) { _Float16 h = (_Float16) x; uint16_t b; std::memcpy(&b, &h, 2); return b; }
static float h2f(uint16_t b) { _Float16 h; std::memcpy(&h, &b, 2); return (float) h; }
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    HMODULE dll = LoadLibraryA(argv[1]);
    if (!dll) { std::printf("LoadLibrary failed\n"); return 1; }
    auto open = sym<sce_open_fn>(dll, "sce_open");
    auto close = sym<sce_close_fn>(dll, "sce_close");
    auto put = sym<sce_put_fn>(dll, "sce_put");
    auto pf_init = sym<sce_pf_init_fn>(dll, "sce_pf_init");
    auto pf_buf = sym<sce_pf_buffers_fn>(dll, "sce_pf_buffers");
    auto pf_launch = sym<sce_pf_launch_fn>(dll, "sce_pf_launch");
    auto pf_wait = sym<sce_pf_wait_fn>(dll, "sce_pf_wait");
    auto info = sym<sce_device_info_fn>(dll, "sce_device_info");
    auto memory = [&](const char* label) { uint64_t f=0,t=0; char name[256]={}; if(info(0,name,sizeof name,&f,&t)) std::printf("VRAM %s %llu\n",label,(unsigned long long)f); };
    auto hash = [&](const char* label, const uint16_t* p, size_t n) {
        uint64_t v=14695981039346656037ull;
        for(size_t i=0;i<n;++i){v^=p[i]&255u;v*=1099511628211ull;v^=p[i]>>8;v*=1099511628211ull;}
        std::printf("OUTPUT_HASH %s %016llx\n",label,(unsigned long long)v);
    };
    strata::Exl3BlobReader rd(argv[2]);
    if (!rd.ok()) return 1;
    const auto& d = rd.desc();
    SceDesc sd{};
    sd.H = d.gate.in(); sd.FF = d.gate.out(); sd.cb = d.gate.cb; sd.blob_bytes = d.blob_bytes;
    const strata::core::Exl3RoleDesc* roles[] = {&d.gate, &d.up, &d.down};
    for (int i = 0; i < 3; ++i) { sd.tr[i] = (uint32_t) roles[i]->trellis_off; sd.su[i] = (uint32_t) roles[i]->suh_off; sd.sv[i] = (uint32_t) roles[i]->svh_off; sd.bits[i] = roles[i]->bits; }
    const int H = sd.H, ns = 16;
    char err[512] = {};
    void* h = open(0, &sd, ns, 64, 8, err, sizeof err);
    if (!h) { std::printf("open failed: %s\n", err); return 1; }
    std::vector<std::vector<uint8_t>> blobs(ns, std::vector<uint8_t>(d.blob_bytes));
    for (int s = 0; s < ns; ++s) {
        if (!rd.copy_blob((s * 7 + 3) % 48, (s * 37 + 11) % 512, blobs[s].data()) || !put(h, s, blobs[s].data())) { std::printf("upload failed\n"); return 1; }
    }
    const int maxT = 6144, maxR = 64 * 120, maxG = 64;
    int32_t* meta[2]; uint16_t* x16[2]; uint16_t* y16[2];
    memory("before_init");
    for (int c = 0; c < 2; ++c)
        if (!pf_init(h, c, maxT, maxR, maxG) || !pf_buf(h, c, &meta[c], &x16[c], &y16[c])) { std::printf("pf_init/buffers failed ctx %d\n", c); return 1; }
    memory("after_init");
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int T = 512;
    const int nrs[16] = {1, 5, 16, 17, 63, 64, 65, 130, 2, 31, 33, 7, 120, 96, 11, 200};
    std::vector<int> row0(17);
    int R = 0;
    for (int g = 0; g < 16; ++g) { row0[g] = R; R += nrs[g]; }
    row0[16] = R;
    std::uniform_int_distribution<int> tokd(0, T - 1);
    // both contexts at once, different inputs and slot orders; then ctx 0 again with its x kept on the card (tokens < 0)
    for (int c = 0; c < 2; ++c) {
        for (size_t i = 0; i < (size_t) T * H; ++i) x16[c][i] = f2h(dist(rng));
        for (int g = 0; g < 16; ++g) meta[c][g] = c ? 15 - g : g;
        for (int g = 0; g <= 16; ++g) meta[c][16 + g] = row0[g];
        for (int r = 0; r < R; ++r) meta[c][2 * 16 + 1 + r] = tokd(rng);
    }
    double worst = 0, sum = 0; int n = 0;
    auto check = [&](int c) {
        std::vector<float> xf(H), ref(H);
        for (int g = 0; g < 16; ++g)
            for (int r = row0[g]; r < row0[g + 1]; r += (nrs[g] > 8 ? 7 : 1)) {
                const int tok = meta[c][2 * 16 + 1 + r];
                for (int i = 0; i < H; ++i) xf[i] = h2f(x16[c][(size_t) tok * H + i]);
                strata::kernels::cpu::exl3_expert_ffn(d, blobs[meta[c][g]].data(), xf.data(), 1, ref.data());
                double num = 0, den = 0;
                for (int i = 0; i < H; ++i) { const double df = (double) h2f(y16[c][(size_t) r * H + i]) - ref[i]; num += df * df; den += (double) ref[i] * ref[i]; }
                const double rel = std::sqrt(num / std::max(den, 1e-30));
                worst = std::max(worst, rel); sum += rel; ++n;
            }
    };
    if (!pf_launch(h, 0, T, 16, R, meta[0], x16[0], y16[0]) || !pf_launch(h, 1, T, 16, R, meta[1], x16[1], y16[1])) { std::printf("pf launch failed\n"); return 1; }
    if (pf_launch(h, 0, T, 16, R, meta[0], x16[0], y16[0])) { std::printf("busy guard FAIL\n"); return 1; }
    if (!pf_wait(h, 1, nullptr) || !pf_wait(h, 0, nullptr)) { std::printf("pf wait failed\n"); return 1; }
    check(0); check(1);
    hash("irregular0",y16[0],(size_t)R*H);hash("irregular1",y16[1],(size_t)R*H);
    std::memset(y16[0], 0, (size_t) R * H * 2);
    for (int r = 0; r < R; ++r) meta[0][2 * 16 + 1 + r] = tokd(rng);
    if (!pf_launch(h, 0, -T, 16, R, meta[0], x16[0], y16[0]) || !pf_wait(h, 0, nullptr)) { std::printf("pf reuse-x launch failed\n"); return 1; }
    check(0);
    hash("reuse0",y16[0],(size_t)R*H);
    std::printf("cuda prefill: %d rows checked (2 contexts at once, x reuse), worst rel %.2e mean %.2e (threshold 5e-3)\n", n, worst, sum / n);
    // timing: 64 groups x 120 rows over 6144 tokens (slots reused), the full call incl. copies; one context, then two at once
    {
        const int G = 64, rows = G * 120;
        std::uniform_int_distribution<int> tk2(0, maxT - 1);
        for (int c = 0; c < 2; ++c) {
            for (size_t i = 0; i < (size_t) maxT * H; ++i) x16[c][i] = f2h(dist(rng));
            for (int g = 0; g < G; ++g) meta[c][g] = g % ns;
            for (int g = 0; g <= G; ++g) meta[c][G + g] = g * 120;
            for (int r = 0; r < rows; ++r) meta[c][2 * G + 1 + r] = tk2(rng);
        }
        for (int w = 0; w < 5; ++w) { pf_launch(h, 0, maxT, G, rows, meta[0], x16[0], y16[0]); pf_wait(h, 0, nullptr); }
        const int reps = 10;
        double kms = 0, wall = 0;
        for (int w = 0; w < reps; ++w) {
            const auto t0 = std::chrono::steady_clock::now();
            double ms = 0;
            if (!pf_launch(h, 0, maxT, G, rows, meta[0], x16[0], y16[0]) || !pf_wait(h, 0, &ms)) { std::printf("timing launch failed\n"); return 1; }
            wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            kms += ms;
        }
        double wall_x = 0;
        for (int w = 0; w < reps; ++w) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!pf_launch(h, 0, -maxT, G, rows, meta[0], x16[0], y16[0]) || !pf_wait(h, 0, nullptr)) return 1;
            wall_x += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        double wall2 = 0;
        for (int w = 0; w < reps; ++w) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!pf_launch(h, 0, maxT, G, rows, meta[0], x16[0], y16[0]) || !pf_launch(h, 1, maxT, G, rows, meta[1], x16[1], y16[1]) ||
                !pf_wait(h, 0, nullptr) || !pf_wait(h, 1, nullptr)) return 1;
            wall2 += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        hash("large0",y16[0],(size_t)rows*H);hash("large1",y16[1],(size_t)rows*H);
        const double flop = 2.0 * rows * 3.0 * H * sd.FF;
        std::printf("cuda prefill 64 experts x 120 rows (7680) over 6144 tokens: %.3f ms a call incl. copies (x %.1f MB in, y %.1f MB out); "
                    "kernels %.3f ms (%.1f TFLOPS); x kept on the card %.3f ms; two contexts at once %.3f ms for both\n",
                    wall / reps, maxT * H * 2 / 1e6, rows * H * 2 / 1e6, kms / reps, flop / (kms / reps) / 1e9, wall_x / reps, wall2 / reps);
    }
    close(h);
    const bool ok = worst <= 5e-3;
    std::printf("EXL3 CUDA prefill parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
