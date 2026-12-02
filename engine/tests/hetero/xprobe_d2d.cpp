// engine/tests/hetero/xprobe_d2d.cpp - GPU -> GPU through host-mapped memory on ONE runtime (HIP, two cards), no model.
//
// Measured in the engine (2026-11-30): with expert parallelism over two R9700s, card 1 saw every flag card 0 pushed
// (no wait error on card 1) while card 0 never saw card 1's return flags (every layer ran to its bound); and the
// native triple's stage on card 1 read wrong data from a mapping the CUDA process had written.  xprobe/mdev covered
// host->device, device->host and CUDA->AMD1, never AMD->AMD.  Here: a producer kernel on card P writes a payload,
// fences at system scope and raises a flag (as ep_send_rows / ep_push); a consumer kernel on card C spins on the flag
// with volatile loads and checks the payload - per iteration, both directions, three kinds of memory:
//   hostalloc   hipHostMalloc(Mapped|Portable)  (the engine's mapped())
//   coherent    hipHostMalloc(Mapped|Portable|Coherent)
//   register    a pageable allocation hipHostRegister'ed (Mapped|Portable)
// Bounded spins; a timeout is counted, not hung.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <thread>
#include <atomic>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("FAIL %s: %s\n", #x, hipGetErrorString(e_)); return 2; } } while (0)

constexpr int kWords = 12804;   // one 51 KB hand-off row

__global__ void produce(uint32_t* payload, volatile uint32_t* flag, uint32_t epoch) {
    for (int i = threadIdx.x; i < kWords; i += blockDim.x) payload[i] = epoch * 2654435761u ^ (uint32_t) i;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) { *flag = epoch; __threadfence_system(); }
}
__global__ void consume(const volatile uint32_t* payload, const volatile uint32_t* flag, uint32_t epoch, uint32_t* res) {
    __shared__ int seen;
    if (threadIdx.x == 0) {
        unsigned long long spins = 0;
        while (*flag < epoch && ++spins < 50000000ull) {}
        seen = *flag >= epoch;
        __threadfence_system();
    }
    __syncthreads();
    uint32_t bad = 0;
    for (int i = threadIdx.x; i < kWords; i += blockDim.x) bad += payload[i] != (epoch * 2654435761u ^ (uint32_t) i);
    atomicAdd(&res[1], bad);
    if (threadIdx.x == 0) res[0] += seen ? 0u : 1u;
}

struct Buf { void* h = nullptr; void* d[2] = {}; const char* kind = ""; };

// ---- "pingpong": the engine's EP window shape - ONE graph per card per window, `rounds` layers each.  Card 0 per
// round: push (flag = epoch) then a bounded spin for the return flag (stamping how long it waited); card 1 per round:
// a bounded spin for the push, `extra` dummy kernels (the plan / EXL3 compute stand-ins), then the return flag.
__global__ void pp_flag(volatile uint32_t* f, uint32_t v) { if (threadIdx.x == 0) { __threadfence_system(); *f = v; __threadfence_system(); } }
__global__ void pp_wait(const volatile uint32_t* f, uint32_t v, uint32_t* timeouts, unsigned long long ticks) {
    if (threadIdx.x != 0) return;
    const unsigned long long t0 = wall_clock64();   // a TIME bound (each spin is a PCIe read: a spin count is no clock)
    while (*f < v) { if (wall_clock64() - t0 > ticks) { atomicAdd(timeouts, 1u); return; } }
    __threadfence_system();
}
__global__ void pp_dummy(uint32_t* x) { if (threadIdx.x == 0) x[0] += 1; }

static unsigned long long g_ticks = 5000000ull;   // 50 ms at the device's wall clock rate (set in main)

// ---- "late": is a submission to card P delayed while card C is ALREADY spinning?  Card C launches a wait (bound
// `bound_ms`), the host sleeps `sleep_ms` so the spin is surely running, then launches card P's flag kernel.  The wait
// ends ~sleep_ms after launch if P's submission is independent, or at its bound if it is held behind C's spin.
static int late(int C, int P, int sleep_ms, int bound_ms, int reps) {
    void* h = nullptr;
    HC(hipSetDevice(0));
    HC(hipHostMalloc(&h, 4096, hipHostMallocMapped | hipHostMallocPortable));
    std::memset(h, 0, 4096);
    void* d[2];
    for (int k = 0; k < 2; ++k) { HC(hipSetDevice(k)); HC(hipHostGetDevicePointer(&d[k], h, 0)); }
    uint32_t* to = nullptr;
    hipStream_t sc, sp;
    HC(hipSetDevice(C)); HC(hipMalloc(&to, 4)); HC(hipMemset(to, 0, 4)); HC(hipStreamCreateWithFlags(&sc, hipStreamNonBlocking));
    HC(hipSetDevice(P)); HC(hipStreamCreateWithFlags(&sp, hipStreamNonBlocking));
    const unsigned long long ticks = g_ticks / 50ull * (unsigned long long) bound_ms;
    int bad = 0;
    for (int r = 1; r <= reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        HC(hipSetDevice(C));
        hipLaunchKernelGGL(pp_wait, dim3(1), dim3(32), 0, sc, (const volatile uint32_t*) d[C], (uint32_t) r, to, ticks);
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        const double t_launch = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        HC(hipSetDevice(P));
        hipLaunchKernelGGL(pp_flag, dim3(1), dim3(32), 0, sp, (volatile uint32_t*) d[P], (uint32_t) r);
        HC(hipStreamSynchronize(sp));
        const double t_flag = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        HC(hipSetDevice(C)); HC(hipStreamSynchronize(sc));
        const double t_wait = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        uint32_t tn = 0; HC(hipMemcpy(&tn, to, 4, hipMemcpyDeviceToHost)); HC(hipMemset(to, 0, 4));
        std::printf("LATE spin on %d, flag from %d: flag launched %.1f ms, flag kernel done %.1f ms, wait done %.1f ms, timed out %u (bound %d ms)\n",
                    C, P, t_launch, t_flag, t_wait, tn, bound_ms);
        bad += tn != 0;
    }
    return bad;
}
static int g_flusher = 0;   // > 0: a host thread queries both streams every g_flusher microseconds
static int g_plain = 0;   // 1: the peer (card 1) launches plainly from a host thread; 2: card 0 plain, peer graph; 3: both plain
static int pingpong(int rounds, int extra, int windows, int extra0 = 0) {
    const size_t bytes = (size_t) (2 * rounds + 2) * 64;
    void* h = nullptr;
    HC(hipSetDevice(0));
    HC(hipHostMalloc(&h, bytes, hipHostMallocMapped | hipHostMallocPortable));
    std::memset(h, 0, bytes);
    void* d[2];
    for (int k = 0; k < 2; ++k) { HC(hipSetDevice(k)); HC(hipHostGetDevicePointer(&d[k], h, 0)); }
    uint32_t *to0 = nullptr, *to1 = nullptr, *dm = nullptr, *dm0 = nullptr;
    hipStream_t s0, s1;
    HC(hipSetDevice(0)); HC(hipMalloc(&to0, 4)); HC(hipMemset(to0, 0, 4)); HC(hipMalloc(&dm0, 4)); HC(hipStreamCreateWithFlags(&s0, hipStreamNonBlocking));
    HC(hipSetDevice(1)); HC(hipMalloc(&to1, 4)); HC(hipMemset(to1, 0, 4)); HC(hipMalloc(&dm, 4)); HC(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    int bad = 0;
    for (int w = 1; w <= windows; ++w) {
        auto push = [&](int k, int r) { return (volatile uint32_t*) ((uint8_t*) d[k] + (size_t) r * 64); };
        auto ret = [&](int k, int r) { return (volatile uint32_t*) ((uint8_t*) d[k] + (size_t) (rounds + 1 + r) * 64); };
        hipGraph_t g0 = nullptr, g1 = nullptr; hipGraphExec_t e0 = nullptr, e1 = nullptr;
        HC(hipSetDevice(1)); HC(hipStreamBeginCapture(s1, hipStreamCaptureModeThreadLocal));
        for (int r = 0; r < rounds; ++r) {
            hipLaunchKernelGGL(pp_wait, dim3(1), dim3(32), 0, s1, (const volatile uint32_t*) push(1, r), (uint32_t) w, to1, g_ticks);
            for (int x = 0; x < extra; ++x) hipLaunchKernelGGL(pp_dummy, dim3(1), dim3(32), 0, s1, dm);
            hipLaunchKernelGGL(pp_flag, dim3(1), dim3(32), 0, s1, ret(1, r), (uint32_t) w);
        }
        HC(hipStreamEndCapture(s1, &g1)); HC(hipGraphInstantiate(&e1, g1, nullptr, nullptr, 0));
        HC(hipSetDevice(0)); HC(hipStreamBeginCapture(s0, hipStreamCaptureModeThreadLocal));
        for (int r = 0; r < rounds; ++r) {
            hipLaunchKernelGGL(pp_flag, dim3(1), dim3(32), 0, s0, push(0, r), (uint32_t) w);
            for (int x = 0; x < extra0; ++x) hipLaunchKernelGGL(pp_dummy, dim3(1), dim3(32), 0, s0, dm0);   // card 0's own layer work
            hipLaunchKernelGGL(pp_wait, dim3(1), dim3(32), 0, s0, (const volatile uint32_t*) ret(0, r), (uint32_t) w, to0, g_ticks);
        }
        HC(hipStreamEndCapture(s0, &g0)); HC(hipGraphInstantiate(&e0, g0, nullptr, nullptr, 0));
        auto peer_plain = [&] {
            hipSetDevice(1);
            for (int r = 0; r < rounds; ++r) {
                hipLaunchKernelGGL(pp_wait, dim3(1), dim3(32), 0, s1, (const volatile uint32_t*) push(1, r), (uint32_t) w, to1, g_ticks);
                for (int x = 0; x < extra; ++x) hipLaunchKernelGGL(pp_dummy, dim3(1), dim3(32), 0, s1, dm);
                hipLaunchKernelGGL(pp_flag, dim3(1), dim3(32), 0, s1, ret(1, r), (uint32_t) w);
            }
        };
        auto card0_plain = [&] {
            hipSetDevice(0);
            for (int r = 0; r < rounds; ++r) {
                hipLaunchKernelGGL(pp_flag, dim3(1), dim3(32), 0, s0, push(0, r), (uint32_t) w);
                for (int x = 0; x < extra0; ++x) hipLaunchKernelGGL(pp_dummy, dim3(1), dim3(32), 0, s0, dm0);
                hipLaunchKernelGGL(pp_wait, dim3(1), dim3(32), 0, s0, (const volatile uint32_t*) ret(0, r), (uint32_t) w, to0, g_ticks);
            }
        };
        // 4: both plain, with the command processor's memory ops instead of spinning kernels (no SIMD spin at all)
        auto peer_ops = [&] {
            hipSetDevice(1);
            for (int r = 0; r < rounds; ++r) {
                hipStreamWaitValue32(s1, (void*) push(1, r), (uint32_t) w, hipStreamWaitValueGte, 0xffffffffu);
                for (int x = 0; x < extra; ++x) hipLaunchKernelGGL(pp_dummy, dim3(1), dim3(32), 0, s1, dm);
                hipStreamWriteValue32(s1, (void*) ret(1, r), (uint32_t) w, 0);
            }
        };
        auto card0_ops = [&] {
            hipSetDevice(0);
            for (int r = 0; r < rounds; ++r) {
                hipStreamWriteValue32(s0, (void*) push(0, r), (uint32_t) w, 0);
                for (int x = 0; x < extra0; ++x) hipLaunchKernelGGL(pp_dummy, dim3(1), dim3(32), 0, s0, dm0);
                hipStreamWaitValue32(s0, (void*) ret(0, r), (uint32_t) w, hipStreamWaitValueGte, 0xffffffffu);
            }
        };
        const auto t0 = std::chrono::steady_clock::now();
        // g_flusher: a host thread that queries both streams in a loop while the window runs - a query submits the
        // runtime's batched commands (the targeted alternative to GPU_FLUSH_ON_EXECUTION for the whole process)
        std::atomic<bool> fl_stop{false};
        std::thread fl;
        if (g_flusher) fl = std::thread([&] {
            while (!fl_stop.load()) { hipSetDevice(1); (void) hipStreamQuery(s1); hipSetDevice(0); (void) hipStreamQuery(s0); std::this_thread::sleep_for(std::chrono::microseconds(g_flusher)); }
        });
        std::thread pt;
        if (g_plain == 4) { pt = std::thread(peer_ops); card0_ops(); pt.join(); goto synced; }
        if (g_plain == 1 || g_plain == 3) pt = std::thread(peer_plain);   // a host thread of its own, as a peer service would
        else { HC(hipSetDevice(1)); HC(hipGraphLaunch(e1, s1)); }       // the peer first, as the engine
        if (g_plain == 2 || g_plain == 3) card0_plain();
        else { HC(hipSetDevice(0)); HC(hipGraphLaunch(e0, s0)); }
        if (pt.joinable()) pt.join();
      synced:
        auto stop_flusher = [&] { fl_stop.store(true); if (fl.joinable()) fl.join(); };
        HC(hipStreamSynchronize(s0));
        HC(hipSetDevice(1)); HC(hipStreamSynchronize(s1));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stop_flusher();
        uint32_t t0n = 0, t1n = 0;
        HC(hipSetDevice(0)); HC(hipMemcpy(&t0n, to0, 4, hipMemcpyDeviceToHost)); HC(hipMemset(to0, 0, 4));
        HC(hipSetDevice(1)); HC(hipMemcpy(&t1n, to1, 4, hipMemcpyDeviceToHost)); HC(hipMemset(to1, 0, 4));
        std::printf("PINGPONG flusher %d us plain %d rounds %d card0 extra %d peer extra %d window %d: %.2f ms (%.1f us/round), card0 wait timeouts %u, card1 wait timeouts %u, peer graph nodes %d\n",
                    g_flusher, g_plain, rounds, extra0, extra, w, ms, 1000.0 * ms / rounds, t0n, t1n, rounds * (extra + 2));
        bad += (t0n != 0 || t1n != 0);
        hipGraphExecDestroy(e0); hipGraphExecDestroy(e1); hipGraphDestroy(g0); hipGraphDestroy(g1);
    }
    return bad;
}

static bool g_graph = false;   // argv[2] == "graph": each side's kernel is a captured graph (as the engine's windows)
static int run_case(const Buf& b, int P, int C, int iters) {
    uint32_t* host = (uint32_t*) b.h;
    std::memset(host, 0, (kWords + 64) * 4);
    uint32_t* res = nullptr;
    HC(hipSetDevice(C));
    HC(hipMalloc(&res, 8));
    HC(hipMemset(res, 0, 8));
    hipStream_t sp, sc;
    HC(hipSetDevice(P)); HC(hipStreamCreateWithFlags(&sp, hipStreamNonBlocking));
    HC(hipSetDevice(C)); HC(hipStreamCreateWithFlags(&sc, hipStreamNonBlocking));
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 1; it <= iters; ++it) {
        if (g_graph) {   // capture both sides as graphs for this epoch, launch consumer first (the engine's order)
            hipGraph_t gc = nullptr, gp = nullptr; hipGraphExec_t ec = nullptr, ep = nullptr;
            HC(hipSetDevice(C)); HC(hipStreamBeginCapture(sc, hipStreamCaptureModeThreadLocal));
            hipLaunchKernelGGL(consume, dim3(1), dim3(256), 0, sc, (const volatile uint32_t*) ((uint32_t*) b.d[C] + 64),
                               (const volatile uint32_t*) b.d[C], (uint32_t) it, res);
            HC(hipStreamEndCapture(sc, &gc)); HC(hipGraphInstantiate(&ec, gc, nullptr, nullptr, 0));
            HC(hipSetDevice(P)); HC(hipStreamBeginCapture(sp, hipStreamCaptureModeThreadLocal));
            hipLaunchKernelGGL(produce, dim3(1), dim3(256), 0, sp, (uint32_t*) b.d[P] + 64, (volatile uint32_t*) b.d[P], (uint32_t) it);
            HC(hipStreamEndCapture(sp, &gp)); HC(hipGraphInstantiate(&ep, gp, nullptr, nullptr, 0));
            HC(hipSetDevice(C)); HC(hipGraphLaunch(ec, sc));
            HC(hipSetDevice(P)); HC(hipGraphLaunch(ep, sp));
            HC(hipStreamSynchronize(sp));
            HC(hipSetDevice(C)); HC(hipStreamSynchronize(sc));
            hipGraphExecDestroy(ec); hipGraphExecDestroy(ep); hipGraphDestroy(gc); hipGraphDestroy(gp);
            continue;
        }
        HC(hipSetDevice(C));   // the consumer first: it spins until the producer's flag arrives
        hipLaunchKernelGGL(consume, dim3(1), dim3(256), 0, sc, (const volatile uint32_t*) ((uint32_t*) b.d[C] + 64),
                           (const volatile uint32_t*) b.d[C], (uint32_t) it, res);
        HC(hipSetDevice(P));
        hipLaunchKernelGGL(produce, dim3(1), dim3(256), 0, sp, (uint32_t*) b.d[P] + 64, (volatile uint32_t*) b.d[P], (uint32_t) it);
        HC(hipStreamSynchronize(sp));
        HC(hipSetDevice(C));
        HC(hipStreamSynchronize(sc));
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    uint32_t r[2] = {};
    HC(hipSetDevice(C));
    HC(hipMemcpy(r, res, 8, hipMemcpyDeviceToHost));
    // host view after the last iteration: what the producer wrote, as the CPU sees it
    uint32_t hbad = 0;
    for (int i = 0; i < kWords; ++i) hbad += host[64 + i] != ((uint32_t) iters * 2654435761u ^ (uint32_t) i);
    std::printf("CASE %s%-9s producer %d -> consumer %d: %d iters, flag never seen %u, payload words wrong %u (of %u), host view wrong %u, %.1f us/iter\n",
                g_graph ? "graph/" : "", b.kind, P, C, iters, r[0], r[1], (unsigned) (iters * kWords), hbad, us);
    hipFree(res);
    HC(hipSetDevice(P)); hipStreamDestroy(sp);
    HC(hipSetDevice(C)); hipStreamDestroy(sc);
    return (r[0] || r[1] || hbad) ? 1 : 0;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    g_graph = argc > 2 && std::strcmp(argv[2], "graph") == 0;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (int k = 0; k < 2; ++k) {   // the lead's check: the per-device wall clock rate (kHz), not an assumed 100 MHz
        int khz = 0;
        HC(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, k));
        std::printf("WALLCLOCK device %d: %d kHz\n", k, khz);
        if (k == 0 && khz > 0) g_ticks = (unsigned long long) khz * 50ull;   // 50 ms
    }
    if (argc > 2 && std::strcmp(argv[2], "late") == 0) {   // late <reps>: both directions, 20 ms sleep, 1000 ms bound
        const int bad = late(0, 1, 20, 1000, iters) + late(1, 0, 20, 1000, iters);
        std::printf("RESULT late fails %d\n", bad);
        return bad ? 1 : 0;
    }
    if (argc > 2 && std::strcmp(argv[2], "pingpong") == 0) {   // pingpong <windows> <rounds> <extra>
        const int rounds = argc > 3 ? std::atoi(argv[3]) : 48, extra = argc > 4 ? std::atoi(argv[4]) : 4;
        const int extra0 = argc > 5 ? std::atoi(argv[5]) : 0;
        if (argc > 6) g_ticks = g_ticks / 50ull * (unsigned long long) std::atoi(argv[6]);   // the wait bound in ms
        if (argc > 7) g_plain = std::atoi(argv[7]);
        if (argc > 8) g_flusher = std::atoi(argv[8]);
        const int bad = pingpong(rounds, extra, iters, extra0);
        std::printf("RESULT pingpong fails %d\n", bad);
        return bad ? 1 : 0;
    }
    int n = 0;
    HC(hipGetDeviceCount(&n));
    if (n < 2) { std::printf("FAIL need 2 devices, %d visible\n", n); return 2; }
    const size_t bytes = (size_t) (kWords + 64) * 4;
    std::vector<Buf> bufs(3);
    bufs[0].kind = "hostalloc"; bufs[1].kind = "coherent"; bufs[2].kind = "register";
    HC(hipSetDevice(0));
    HC(hipHostMalloc(&bufs[0].h, bytes, hipHostMallocMapped | hipHostMallocPortable));
    HC(hipHostMalloc(&bufs[1].h, bytes, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent));
    bufs[2].h = std::malloc(bytes + 65536);
    bufs[2].h = (void*) (((uintptr_t) bufs[2].h + 65535) & ~(uintptr_t) 65535);
    HC(hipHostRegister(bufs[2].h, bytes, hipHostRegisterMapped | hipHostRegisterPortable));
    for (auto& b : bufs)
        for (int d = 0; d < 2; ++d) { HC(hipSetDevice(d)); HC(hipHostGetDevicePointer(&b.d[d], b.h, 0)); }
    int fails = 0;
    for (auto& b : bufs) {
        fails += run_case(b, 1, 0, iters);   // the EP return direction (card 1 -> card 0)
        fails += run_case(b, 0, 1, iters);   // the EP push direction (card 0 -> card 1)
    }
    std::printf("RESULT fails %d\n", fails);
    return fails ? 1 : 0;
}
