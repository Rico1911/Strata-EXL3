// xprobe HIP driver (AMD R9700, gfx1201): creates the named mapping, registers it with HIP (mapped), starts the CUDA
// worker (xprobe_cuda.exe, no inherited handles), then runs two GPU-driven phases and verifies every reply word on the
// GPU.  Phase 1: 64-byte payloads, kernels only (pure signalling round trip). Phase 2: `rows` hand-off rows of 51216 B
// per step through device memory with DMA both ways (the remote-stage shape).  Prints one RESULT line (JSON).
// Usage: xprobe_hip.exe <worker exe> [hip device] [cuda device] [iters1] [iters2] [rows]
#include "xprobe_common.h"
#include <hip/hip_runtime.h>
#include <windows.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace xprobe;

__device__ __forceinline__ unsigned long long now_ns() { return wall_clock64() * 10ull; }   // 100 MHz (engine's own)
__global__ void wait_ge(const volatile uint32_t* flag, uint32_t v, volatile uint32_t* err) {
    const unsigned long long t0 = now_ns();
    while (*flag < v) {
        __builtin_amdgcn_s_sleep(1);
        if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); break; }
    }
    __threadfence_system();
}
__global__ void raise_flag(volatile uint32_t* flag, uint32_t v) {
    __threadfence_system();
    *flag = v;
    __threadfence_system();
}
__global__ void publish_small(volatile uint32_t* out, uint32_t i) {
    if (threadIdx.x < 16) out[threadIdx.x] = pattern(threadIdx.x, i);
}
__global__ void verify_small(const volatile uint32_t* in, uint32_t i, volatile uint32_t* err) {
    const uint32_t t = threadIdx.x;
    if (t < 16 && in[t] != xform(pattern(t, i), i)) atomicAdd((uint32_t*) err, 1u);
}
__global__ void fill_big(uint32_t* buf, uint64_t words, uint32_t i) {
    for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < words; w += (uint64_t) gridDim.x * blockDim.x)
        buf[w] = pattern(w, i);
}
__global__ void verify_big(const uint32_t* buf, uint64_t words, uint32_t i, volatile uint32_t* err) {
    uint32_t bad = 0;
    for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < words; w += (uint64_t) gridDim.x * blockDim.x)
        bad += buf[w] != xform(pattern(w, i), i);
    if (bad) atomicAdd((uint32_t*) err, bad);
}

__global__ void persist_small(uint8_t* dv, volatile uint32_t* seq_a, volatile uint32_t* seq_b, uint32_t iters, uint32_t off,
                              volatile uint32_t* err) {
    __shared__ int dead;
    if (threadIdx.x == 0) dead = 0;
    __syncthreads();
    for (uint32_t i = 1; i <= iters && !dead; ++i) {
        if (threadIdx.x < 16) ((volatile uint32_t*) (dv + a_slot(i)))[threadIdx.x] = pattern(threadIdx.x, i);
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            *seq_a = off + i;
            const unsigned long long t0 = now_ns();
            while (*seq_b < off + i)
                if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); dead = 1; break; }
            __threadfence_system();
        }
        __syncthreads();
        if (!dead && threadIdx.x < 16 && ((const volatile uint32_t*) (dv + b_slot(i)))[threadIdx.x] != xform(pattern(threadIdx.x, i), i))
            atomicAdd((uint32_t*) err, 1u);
    }
}
// phase 4: rows written straight into the mapping (zero copy), the last block raises seq_a
__global__ void publish_rows(uint8_t* dv, volatile uint32_t* seq_a, uint32_t want, uint32_t i, uint64_t words, uint32_t* counter) {
    volatile uint32_t* out = (volatile uint32_t*) (dv + a_slot(i));
    for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < words; w += (uint64_t) gridDim.x * blockDim.x)
        out[w] = pattern(w, i);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
        *(volatile uint32_t*) counter = 0u;
        __threadfence_system();
        *seq_a = want;
    }
}
__global__ void wait_verify_rows(const uint8_t* dv, const volatile uint32_t* seq_b, uint32_t want, uint32_t i, uint64_t words,
                                 volatile uint32_t* err) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        ok = 1;
        const unsigned long long t0 = now_ns();
        while (*seq_b < want)
            if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); ok = 0; break; }
        __threadfence_system();
    }
    __syncthreads();
    uint32_t bad = 0;
    const volatile uint32_t* in = (const volatile uint32_t*) (dv + b_slot(i));
    if (ok)
        for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < words; w += (uint64_t) gridDim.x * blockDim.x)
            bad += in[w] != xform(pattern(w, i), i);
    if (bad) atomicAdd((uint32_t*) err, bad);
}

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void nt_store(uint4 v, uint4* p) { u32x4 x = {v.x, v.y, v.z, v.w}; __builtin_nontemporal_store(x, (u32x4*) p); }
__device__ __forceinline__ uint4 nt_load(const uint4* p) { const u32x4 x = __builtin_nontemporal_load((const u32x4*) p); return make_uint4(x.x, x.y, x.z, x.w); }
__device__ __forceinline__ uint4 pattern4(uint64_t v, uint32_t i) {
    return make_uint4(pattern(4 * v, i), pattern(4 * v + 1, i), pattern(4 * v + 2, i), pattern(4 * v + 3, i));
}
__device__ __forceinline__ uint4 expect4(uint64_t v, uint32_t i) {
    return make_uint4(xform(pattern(4 * v, i), i), xform(pattern(4 * v + 1, i), i), xform(pattern(4 * v + 2, i), i),
                      xform(pattern(4 * v + 3, i), i));
}
__global__ void publish_rows4(uint8_t* dv, volatile uint32_t* seq_a, uint32_t want, uint32_t i, uint64_t vecs, uint32_t* counter) {
    uint4* out = (uint4*) (dv + a_slot(i));
    for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < vecs; w += (uint64_t) gridDim.x * blockDim.x)
        nt_store(pattern4(w, i), out + w);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
        *(volatile uint32_t*) counter = 0u;
        __threadfence_system();
        *seq_a = want;
    }
}
__global__ void wait_verify_rows4(const uint8_t* dv, const volatile uint32_t* seq_b, uint32_t want, uint32_t i, uint64_t vecs,
                                  volatile uint32_t* err) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        ok = 1;
        const unsigned long long t0 = now_ns();
        while (*seq_b < want)
            if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); ok = 0; break; }
        __threadfence_system();
    }
    __syncthreads();
    uint32_t bad = 0;
    const uint4* in = (const uint4*) (dv + b_slot(i));
    if (ok)
        for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < vecs; w += (uint64_t) gridDim.x * blockDim.x) {
            const uint4 v = nt_load(in + w), e = expect4(w, i);
            bad += (v.x != e.x) + (v.y != e.y) + (v.z != e.z) + (v.w != e.w);
        }
    if (bad) atomicAdd((uint32_t*) err, bad);
}
// phase 6: one persistent block per side, 16-byte vectors, payload latency without launches
__global__ void persist_rows4(uint8_t* dv, volatile uint32_t* seq_a, volatile uint32_t* seq_b, uint32_t iters, uint32_t off,
                              uint64_t vecs, volatile uint32_t* err) {
    __shared__ int dead;
    if (threadIdx.x == 0) dead = 0;
    __syncthreads();
    for (uint32_t i = 1; i <= iters && !dead; ++i) {
        uint4* out = (uint4*) (dv + a_slot(i));
        for (uint64_t w = threadIdx.x; w < vecs; w += blockDim.x) nt_store(pattern4(w, i), out + w);
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            *seq_a = off + i;
            const unsigned long long t0 = now_ns();
            while (*seq_b < off + i)
                if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); dead = 1; break; }
            __threadfence_system();
        }
        __syncthreads();
        if (dead) break;
        uint32_t bad = 0;
        const uint4* in = (const uint4*) (dv + b_slot(i));
        for (uint64_t w = threadIdx.x; w < vecs; w += blockDim.x) {
            const uint4 v = nt_load(in + w), e = expect4(w, i);
            bad += (v.x != e.x) + (v.y != e.y) + (v.z != e.z) + (v.w != e.w);
        }
        if (bad) atomicAdd((uint32_t*) err, bad);
        __syncthreads();
    }
}

__global__ void publish_rows4_f1(uint8_t* dv, volatile uint32_t* seq_a, uint32_t want, uint32_t i, uint64_t vecs, uint32_t* counter) {
    uint4* out = (uint4*) (dv + a_slot(i));
    for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < vecs; w += (uint64_t) gridDim.x * blockDim.x)
        nt_store(pattern4(w, i), out + w);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(counter, 1u) == gridDim.x - 1) {
            *(volatile uint32_t*) counter = 0u;
            __threadfence_system();
            *seq_a = want;
        }
    }
}

__global__ void verify_rows4(const uint8_t* dv, uint32_t i, uint64_t vecs, volatile uint32_t* err) {
    uint32_t bad = 0;
    const uint4* in = (const uint4*) (dv + b_slot(i));
    for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < vecs; w += (uint64_t) gridDim.x * blockDim.x) {
        const uint4 v = nt_load(in + w), e = expect4(w, i);
        bad += (v.x != e.x) + (v.y != e.y) + (v.z != e.z) + (v.w != e.w);
    }
    if (bad) atomicAdd((uint32_t*) err, bad);
}

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "xprobe_hip: %s: %s\n", #x, hipGetErrorString(e_)); return 2; } } while (0)

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: xprobe_hip <worker exe> [hipdev] [cudadev] [iters1] [iters2] [rows]\n"); return 1; }
    const int hdev = argc > 2 ? std::atoi(argv[2]) : 0;
    const char* cdev = argc > 3 ? argv[3] : "0";
    const uint32_t it1 = argc > 4 ? (uint32_t) std::atoi(argv[4]) : 2000, it2 = argc > 5 ? (uint32_t) std::atoi(argv[5]) : 500;
    const uint32_t rows = argc > 6 ? (uint32_t) std::atoi(argv[6]) : 8;
    const uint32_t bytes = rows * 51216u;
    if (rows < 1 || bytes > kPayloadMax) { std::fprintf(stderr, "xprobe_hip: rows 1..8\n"); return 1; }
    const std::string name = "Local\\strata-xprobe-" + std::to_string(GetCurrentProcessId());
    HANDLE map = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, (DWORD) (kBytes >> 32), (DWORD) kBytes, name.c_str());
    if (!map) { std::fprintf(stderr, "xprobe_hip: CreateFileMapping %lu\n", GetLastError()); return 3; }
    uint8_t* view = (uint8_t*) MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, kBytes);
    if (!view) return 3;
    std::memset(view, 0, kBytes);
    HC(hipSetDevice(hdev));
    hipDeviceProp_t p{};
    HC(hipGetDeviceProperties(&p, hdev));
    std::fprintf(stderr, "xprobe_hip: device %d %s %s\n", hdev, p.name, p.gcnArchName);
    // [regdev] (argv 7, default = hipdev): the device current at registration, as the hetero leader registers on its
    // main device and a later stage on ANOTHER device reads the mapping (P0 hetero ladder B)
    const int regdev = argc > 7 ? std::atoi(argv[7]) : hdev;
    HC(hipSetDevice(regdev));
    HC(hipHostRegister(view, kBytes, hipHostRegisterMapped | hipHostRegisterPortable));
    HC(hipSetDevice(hdev));
    std::fprintf(stderr, "xprobe_hip: registered with device %d current, kernels on device %d\n", regdev, hdev);
    uint8_t* dv = nullptr;
    HC(hipHostGetDevicePointer((void**) &dv, view, 0));
    Ctrl* c = (Ctrl*) view;
    Ctrl* dc = (Ctrl*) dv;
    // the worker: no inherited handles, it opens the mapping by name
    std::string cmd = std::string("\"") + argv[1] + "\" " + name + " " + cdev;
    STARTUPINFOA si{}; si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "xprobe_hip: CreateProcess %lu\n", GetLastError()); return 3;
    }
    auto wait_host = [&](auto pred, int secs) {
        const auto t0 = std::chrono::steady_clock::now();
        while (!pred()) {
            if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) return false;   // the worker died
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(secs)) return false;
            Sleep(1);
        }
        return true;
    };
    if (!wait_host([&] { return c->worker_ready == 1; }, 60)) { std::fprintf(stderr, "xprobe_hip: worker not ready\n"); TerminateProcess(pi.hProcess, 9); return 4; }
    uint32_t *dA = nullptr, *dB = nullptr;
    HC(hipMalloc((void**) &dA, kPayloadMax));
    HC(hipMalloc((void**) &dB, kPayloadMax));
    hipStream_t s;
    HC(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
    double ms[9] = {}, wall[9] = {}, wms[9] = {};
    uint32_t host_bad[9] = {};
    uint32_t* counter = nullptr;
    HC(hipMalloc((void**) &counter, 4));
    HC(hipMemset(counter, 0, 4));
    for (uint32_t phase = 1; phase <= kPhases; ++phase) {
        const uint32_t iters = phase == 1 || phase == 3 ? it1 : it2, off = (phase - 1) * 1000000u;
        c->iters = iters; c->bytes = phase == 1 || phase == 3 ? 64u : bytes; c->phase = phase;
        MemoryBarrier();
        c->go = phase;
        const auto tw0 = std::chrono::steady_clock::now();
        HC(hipEventRecord(e0, s));
        if (phase == 3) persist_small<<<1, 32, 0, s>>>(dv, &dc->seq_a, &dc->seq_b, iters, off, &dc->err_a);
        if (phase == 6) persist_rows4<<<1, 1024, 0, s>>>(dv, &dc->seq_a, &dc->seq_b, iters, off, bytes / 16, &dc->err_a);
        for (uint32_t i = 1; i <= iters && phase == 8; ++i) {
            publish_rows4_f1<<<64, 256, 0, s>>>(dv, &dc->seq_a, off + i, i, bytes / 16, counter);
            wait_ge<<<1, 1, 0, s>>>(&dc->seq_b, off + i, &dc->err_a);
            verify_rows4<<<64, 256, 0, s>>>(dv, i, bytes / 16, &dc->err_a);
        }
        for (uint32_t i = 1; i <= iters && phase == 7; ++i) {
            publish_rows4_f1<<<64, 256, 0, s>>>(dv, &dc->seq_a, off + i, i, bytes / 16, counter);
            wait_verify_rows4<<<64, 256, 0, s>>>(dv, &dc->seq_b, off + i, i, bytes / 16, &dc->err_a);
        }
        for (uint32_t i = 1; i <= iters && phase == 5; ++i) {
            publish_rows4<<<64, 256, 0, s>>>(dv, &dc->seq_a, off + i, i, bytes / 16, counter);
            wait_verify_rows4<<<64, 256, 0, s>>>(dv, &dc->seq_b, off + i, i, bytes / 16, &dc->err_a);
        }
        for (uint32_t i = 1; i <= iters && phase == 4; ++i) {
            publish_rows<<<64, 256, 0, s>>>(dv, &dc->seq_a, off + i, i, bytes / 4, counter);
            wait_verify_rows<<<64, 256, 0, s>>>(dv, &dc->seq_b, off + i, i, bytes / 4, &dc->err_a);
        }
        for (uint32_t i = 1; i <= iters && phase <= 2; ++i) {
            if (phase == 1) {
                publish_small<<<1, 32, 0, s>>>((uint32_t*) (dv + a_slot(i)), i);
            } else {
                fill_big<<<64, 256, 0, s>>>(dA, bytes / 4, i);
                HC(hipMemcpyAsync(view + a_slot(i), dA, bytes, hipMemcpyDeviceToHost, s));
            }
            raise_flag<<<1, 1, 0, s>>>(&dc->seq_a, i + off);
            wait_ge<<<1, 1, 0, s>>>(&dc->seq_b, i + off, &dc->err_a);
            if (phase == 1) {
                verify_small<<<1, 32, 0, s>>>((const uint32_t*) (dv + b_slot(i)), i, &dc->err_a);
            } else {
                HC(hipMemcpyAsync(dB, view + b_slot(i), bytes, hipMemcpyHostToDevice, s));
                verify_big<<<64, 256, 0, s>>>(dB, bytes / 4, i, &dc->err_a);
            }
        }
        HC(hipGetLastError());   // (a failed kernel launch would otherwise pass as zero errors)
        HC(hipEventRecord(e1, s));
        HC(hipStreamSynchronize(s));
        wall[phase] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        float f = 0;
        HC(hipEventElapsedTime(&f, e0, e1));
        ms[phase] = f;
        {   // host readback of the last reply: a second witness besides the GPU verify
            const uint32_t* r = (const uint32_t*) (view + b_slot(iters));
            const uint64_t words = phase == 1 || phase == 3 ? 16u : bytes / 4;
            for (uint64_t w = 0; w < words; ++w) host_bad[phase] += r[w] != xform(pattern(w, iters), iters);
        }
        if (!wait_host([&] { return c->worker_done == phase; }, 120)) { std::fprintf(stderr, "xprobe_hip: worker phase %u incomplete\n", phase); break; }
        wms[phase] = c->worker_ms;
    }
    WaitForSingleObject(pi.hProcess, 30000);
    DWORD wexit = 999;
    GetExitCodeProcess(pi.hProcess, &wexit);
    const uint32_t err_a = c->err_a, err_b = c->err_b;
    std::printf("RESULT {\"hip_device\":\"%s\",\"rows\":%u,\"bytes_each_way\":%u,"
                "\"us_per_step_wall\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f],\"host_bad\":[%u,%u,%u,%u,%u,%u,%u,%u],"
                "\"err_a\":%u,\"err_b\":%u,\"worker_exit\":%lu}\n",
                p.gcnArchName, rows, bytes,
                1000.0 * wall[1] / it1, 1000.0 * wall[2] / it2, 1000.0 * wall[3] / it1, 1000.0 * wall[4] / it2,
                1000.0 * wall[5] / it2, 1000.0 * wall[6] / it2, 1000.0 * wall[7] / it2, 1000.0 * wall[8] / it2,
                host_bad[1], host_bad[2], host_bad[3], host_bad[4], host_bad[5], host_bad[6], host_bad[7], host_bad[8], err_a, err_b, wexit);
    hipHostUnregister(view);
    UnmapViewOfFile(view);
    CloseHandle(map);
    return (err_a == 0 && err_b == 0 && wexit == 0 && host_bad[1] == 0 && host_bad[2] == 0 && host_bad[3] == 0 && host_bad[4] == 0 && host_bad[5] == 0 && host_bad[6] == 0 && host_bad[7] == 0 && host_bad[8] == 0) ? 0 : 6;
}
