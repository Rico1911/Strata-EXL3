// xprobe CUDA worker (RTX 3080 Ti, SM86): opens the HIP driver's named mapping, registers it with the CUDA runtime,
// then for every step i: wait (GPU) for seq_a >= i, read A's payload i, write the transformed reply into B's slot,
// fence, raise seq_b = i.  Phase 1 moves 64 B with kernels only; phase 2 moves `bytes` per step through device memory
// with DMA (cudaMemcpyAsync H2D from the mapping, a kernel, D2H back) - the shape a remote stage's hand-off takes.
// Usage: xprobe_cuda.exe <mapping-name> [device]
#include "xprobe_common.h"
#include <cuda_runtime.h>
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>

using namespace xprobe;

__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// spin until *flag >= v (bounded); on timeout count it in *err (mapped) and fall through
__global__ void wait_ge(const volatile uint32_t* flag, uint32_t v, volatile uint32_t* err) {
    const unsigned long long t0 = now_ns();
    while (*flag < v) {
        if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); break; }
    }
    __threadfence_system();
}
__global__ void raise_flag(volatile uint32_t* flag, uint32_t v) {
    __threadfence_system();
    *flag = v;
    __threadfence_system();
}
// phase 1: 16 words straight from mapped memory to mapped memory
__global__ void reply_small(const volatile uint32_t* in, volatile uint32_t* out, uint32_t i) {
    const int t = threadIdx.x;
    if (t < 16) out[t] = xform(in[t], i);
}
// phase 2: in place on device memory
__global__ void reply_big(uint32_t* buf, uint64_t words, uint32_t i) {
    for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < words; w += (uint64_t) gridDim.x * blockDim.x)
        buf[w] = xform(buf[w], i);
}

// phase 3: ONE persistent kernel for all steps (no launch per step): the true cross-vendor round trip
__global__ void persist_small(uint8_t* dv, volatile uint32_t* seq_a, volatile uint32_t* seq_b, uint32_t iters, uint32_t off,
                              volatile uint32_t* err) {
    __shared__ int dead;
    if (threadIdx.x == 0) dead = 0;
    __syncthreads();
    for (uint32_t i = 1; i <= iters && !dead; ++i) {
        if (threadIdx.x == 0) {
            const unsigned long long t0 = now_ns();
            while (*seq_a < off + i)
                if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); dead = 1; break; }
            __threadfence_system();
        }
        __syncthreads();
        if (dead) break;
        if (threadIdx.x < 16)
            ((volatile uint32_t*) (dv + b_slot(i)))[threadIdx.x] = xform(((const volatile uint32_t*) (dv + a_slot(i)))[threadIdx.x], i);
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) *seq_b = off + i;
    }
}
// phase 4: one fused launch per step: every block waits for A's flag, transforms its share mapped->mapped (zero copy, no
// DMA), and the last block to finish raises seq_b (the engine's handoff_publish counting)
__global__ void fused_rows(uint8_t* dv, volatile uint32_t* seq_a, volatile uint32_t* seq_b, uint32_t want, uint32_t i,
                           uint64_t words, uint32_t* counter, volatile uint32_t* err) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        ok = 1;
        const unsigned long long t0 = now_ns();
        while (*seq_a < want)
            if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); ok = 0; break; }
        __threadfence_system();
    }
    __syncthreads();
    const volatile uint32_t* in = (const volatile uint32_t*) (dv + a_slot(i));
    volatile uint32_t* out = (volatile uint32_t*) (dv + b_slot(i));
    if (ok)
        for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < words; w += (uint64_t) gridDim.x * blockDim.x)
            out[w] = xform(in[w], i);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
        *(volatile uint32_t*) counter = 0u;
        __threadfence_system();
        *seq_b = want;
    }
}

__device__ __forceinline__ uint4 xform4(uint4 v, uint32_t i) { return make_uint4(xform(v.x, i), xform(v.y, i), xform(v.z, i), xform(v.w, i)); }
// phase 5: fused per-step launch like phase 4, 16-byte vector loads/stores on the mapping
__global__ void fused_rows4(uint8_t* dv, volatile uint32_t* seq_a, volatile uint32_t* seq_b, uint32_t want, uint32_t i,
                            uint64_t vecs, uint32_t* counter, volatile uint32_t* err) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        ok = 1;
        const unsigned long long t0 = now_ns();
        while (*seq_a < want)
            if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); ok = 0; break; }
        __threadfence_system();
    }
    __syncthreads();
    const volatile uint4* in = (const volatile uint4*) (dv + a_slot(i));
    volatile uint4* out = (volatile uint4*) (dv + b_slot(i));
    if (ok)
        for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < vecs; w += (uint64_t) gridDim.x * blockDim.x) {
            const uint4 v = const_cast<const uint4&>(in[w]);
            const uint4 r = xform4(v, i);
            const_cast<uint4&>(out[w]) = r;
        }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
        *(volatile uint32_t*) counter = 0u;
        __threadfence_system();
        *seq_b = want;
    }
}
// phase 6: ONE persistent block for all steps, 16-byte vectors (the payload latency without launches)
__global__ void persist_rows4(uint8_t* dv, volatile uint32_t* seq_a, volatile uint32_t* seq_b, uint32_t iters, uint32_t off,
                              uint64_t vecs, volatile uint32_t* err) {
    __shared__ int dead;
    if (threadIdx.x == 0) dead = 0;
    __syncthreads();
    for (uint32_t i = 1; i <= iters && !dead; ++i) {
        if (threadIdx.x == 0) {
            const unsigned long long t0 = now_ns();
            while (*seq_a < off + i)
                if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); dead = 1; break; }
            __threadfence_system();
        }
        __syncthreads();
        if (dead) break;
        const volatile uint4* in = (const volatile uint4*) (dv + a_slot(i));
        volatile uint4* out = (volatile uint4*) (dv + b_slot(i));
        for (uint64_t w = threadIdx.x; w < vecs; w += blockDim.x) {
            const uint4 v = const_cast<const uint4&>(in[w]);
            const_cast<uint4&>(out[w]) = xform4(v, i);
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) *seq_b = off + i;
    }
}

__global__ void fused_rows4_f1(uint8_t* dv, volatile uint32_t* seq_a, volatile uint32_t* seq_b, uint32_t want, uint32_t i,
                               uint64_t vecs, uint32_t* counter, volatile uint32_t* err) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        ok = 1;
        const unsigned long long t0 = now_ns();
        while (*seq_a < want)
            if (now_ns() - t0 > kSpinCapNs) { atomicAdd((uint32_t*) err, 1u); ok = 0; break; }
        __threadfence_system();
    }
    __syncthreads();
    const volatile uint4* in = (const volatile uint4*) (dv + a_slot(i));
    volatile uint4* out = (volatile uint4*) (dv + b_slot(i));
    if (ok)
        for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < vecs; w += (uint64_t) gridDim.x * blockDim.x) {
            const uint4 v = const_cast<const uint4&>(in[w]);
            const_cast<uint4&>(out[w]) = xform4(v, i);
        }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(counter, 1u) == gridDim.x - 1) {
            *(volatile uint32_t*) counter = 0u;
            __threadfence_system();
            *seq_b = want;
        }
    }
}

// phase 8 worker body: no spin (the 1-thread wait_ge launch before it waited), copy + transform, last block raises seq_b
__global__ void copy_rows4(uint8_t* dv, volatile uint32_t* seq_b, uint32_t want, uint32_t i, uint64_t vecs, uint32_t* counter) {
    const volatile uint4* in = (const volatile uint4*) (dv + a_slot(i));
    volatile uint4* out = (volatile uint4*) (dv + b_slot(i));
    for (uint64_t w = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; w < vecs; w += (uint64_t) gridDim.x * blockDim.x) {
        const uint4 v = const_cast<const uint4&>(in[w]);
        const_cast<uint4&>(out[w]) = xform4(v, i);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (atomicAdd(counter, 1u) == gridDim.x - 1) {
            *(volatile uint32_t*) counter = 0u;
            __threadfence_system();
            *seq_b = want;
        }
    }
}

static int fail(const char* what, cudaError_t e) {
    std::fprintf(stderr, "xprobe_cuda: %s: %s\n", what, cudaGetErrorString(e));
    return 2;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: xprobe_cuda <mapping> [device]\n"); return 1; }
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    HANDLE map = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, argv[1]);
    if (!map) { std::fprintf(stderr, "xprobe_cuda: OpenFileMapping failed %lu\n", GetLastError()); return 3; }
    uint8_t* view = (uint8_t*) MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, kBytes);
    if (!view) { std::fprintf(stderr, "xprobe_cuda: MapViewOfFile failed %lu\n", GetLastError()); return 3; }
    cudaError_t e;
    cudaDeviceProp p{};
    if ((e = cudaSetDevice(dev)) != cudaSuccess) return fail("cudaSetDevice", e);
    cudaGetDeviceProperties(&p, dev);
    std::fprintf(stderr, "xprobe_cuda: device %d %s sm_%d%d\n", dev, p.name, p.major, p.minor);
    if ((e = cudaHostRegister(view, kBytes, cudaHostRegisterMapped | cudaHostRegisterPortable)) != cudaSuccess)
        return fail("cudaHostRegister", e);
    uint8_t* dv = nullptr;
    if ((e = cudaHostGetDevicePointer((void**) &dv, view, 0)) != cudaSuccess) return fail("cudaHostGetDevicePointer", e);
    Ctrl* c = (Ctrl*) view;
    Ctrl* dc = (Ctrl*) dv;
    uint32_t* dbuf = nullptr;
    if ((e = cudaMalloc((void**) &dbuf, kPayloadMax)) != cudaSuccess) return fail("cudaMalloc", e);
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    c->worker_ready = 1;
    uint32_t* counter = nullptr;
    if ((e = cudaMalloc((void**) &counter, 4)) != cudaSuccess || (e = cudaMemset(counter, 0, 4)) != cudaSuccess) return fail("counter", e);
    for (int phase = 1; phase <= (int) kPhases; ++phase) {
        const auto tw = std::chrono::steady_clock::now();
        while (c->go != (uint32_t) phase) {   // host handshake once per phase, not per step
            if (std::chrono::steady_clock::now() - tw > std::chrono::seconds(60)) { std::fprintf(stderr, "xprobe_cuda: no go\n"); return 4; }
            Sleep(0);
        }
        const uint32_t iters = c->iters, bytes = c->bytes;
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t off = (uint32_t) (phase - 1) * 1000000u;
        if (phase == 3) persist_small<<<1, 32, 0, s>>>(dv, &dc->seq_a, &dc->seq_b, iters, off, &dc->err_b);
        if (phase == 6) persist_rows4<<<1, 1024, 0, s>>>(dv, &dc->seq_a, &dc->seq_b, iters, off, bytes / 16, &dc->err_b);
        for (uint32_t i = 1; i <= iters && phase == 8; ++i) {
            wait_ge<<<1, 1, 0, s>>>(&dc->seq_a, off + i, &dc->err_b);
            copy_rows4<<<64, 256, 0, s>>>(dv, &dc->seq_b, off + i, i, bytes / 16, counter);
        }
        for (uint32_t i = 1; i <= iters && phase == 7; ++i)
            fused_rows4_f1<<<64, 256, 0, s>>>(dv, &dc->seq_a, &dc->seq_b, off + i, i, bytes / 16, counter, &dc->err_b);
        for (uint32_t i = 1; i <= iters && phase == 5; ++i)
            fused_rows4<<<64, 256, 0, s>>>(dv, &dc->seq_a, &dc->seq_b, off + i, i, bytes / 16, counter, &dc->err_b);
        for (uint32_t i = 1; i <= iters && phase == 4; ++i)
            fused_rows<<<64, 256, 0, s>>>(dv, &dc->seq_a, &dc->seq_b, off + i, i, bytes / 4, counter, &dc->err_b);
        for (uint32_t i = 1; i <= iters && phase <= 2; ++i) {
            wait_ge<<<1, 1, 0, s>>>(&dc->seq_a, i + (phase - 1) * 1000000u, &dc->err_b);
            if (phase == 1) {
                reply_small<<<1, 32, 0, s>>>((const uint32_t*) (dv + a_slot(i)), (uint32_t*) (dv + b_slot(i)), i);
            } else {
                cudaMemcpyAsync(dbuf, view + a_slot(i), bytes, cudaMemcpyHostToDevice, s);
                reply_big<<<64, 256, 0, s>>>(dbuf, bytes / 4, i);
                cudaMemcpyAsync(view + b_slot(i), dbuf, bytes, cudaMemcpyDeviceToHost, s);
            }
            raise_flag<<<1, 1, 0, s>>>(&dc->seq_b, i + (phase - 1) * 1000000u);
            if ((i & 63u) == 0 && (e = cudaGetLastError()) != cudaSuccess) return fail("launch", e);
        }
        if ((e = cudaStreamSynchronize(s)) != cudaSuccess) return fail("sync", e);
        c->worker_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        c->worker_done = (uint32_t) phase;
    }
    const uint32_t err_b = c->err_b;
    cudaFree(dbuf);
    cudaStreamDestroy(s);
    cudaHostUnregister(view);
    UnmapViewOfFile(view);
    CloseHandle(map);
    std::fprintf(stderr, "xprobe_cuda: done, err_b %u\n", err_b);
    return err_b == 0 ? 0 : 5;
}
