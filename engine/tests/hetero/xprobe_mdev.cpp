// engine/tests/hetero/xprobe_mdev.cpp - P0 hetero, ladder B: is ONE registration of a named file mapping (as
// strata::core::HeteroStage registers it: hipHostRegister Mapped|Portable while one device is current, one
// hipHostGetDevicePointer) usable from EVERY AMD device of the leader?  The engine's own layer-split hand-off uses
// hipHostAlloc(Mapped|Portable) instead, and res_pairs_alloc checks per device that the device pointer equals the host
// pointer before sharing it.  No model, no worker: kernels on each device write / read through each device's pointer
// and the host checks every word.  hipHostAlloc is the known-good control.
#include <hip/hip_runtime.h>
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("FAIL %s: %s\n", #x, hipGetErrorString(e_)); return 2; } } while (0)

__global__ void k_write(uint32_t* p, uint32_t n, uint32_t tag) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = tag ^ (i * 2654435761u);
    __threadfence_system();
}
__global__ void k_read(const uint32_t* p, uint32_t n, uint32_t tag, uint32_t* bad) {
    uint32_t b = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) b += p[i] != (tag ^ (i * 2654435761u));
    if (b) atomicAdd(bad, b);
}

static uint32_t host_bad(const uint32_t* p, uint32_t n, uint32_t tag) {
    uint32_t b = 0;
    for (uint32_t i = 0; i < n; ++i) b += ((volatile const uint32_t*) p)[i] != (tag ^ (i * 2654435761u));
    return b;
}

// one buffer (host view `h`), per-device pointers `d[dev]`: every device writes through every pointer (host checks),
// the host writes and every device reads through every pointer (device counts)
static int probe(const char* what, uint32_t* h, const std::vector<void*>& d, uint32_t n) {
    int fails = 0;
    for (size_t dev = 0; dev < d.size(); ++dev)
        for (size_t via = 0; via < d.size(); ++via) {
            if (d[via] == nullptr) continue;
            HC(hipSetDevice((int) dev));
            const uint32_t tag = 0x5A000000u + (uint32_t) (dev * 16 + via);
            for (uint32_t i = 0; i < n; ++i) h[i] = 0xDEADBEEFu;   // poison
            hipLaunchKernelGGL(k_write, dim3(64), dim3(256), 0, 0, (uint32_t*) d[via], n, tag);
            const hipError_t we = hipDeviceSynchronize();
            const uint32_t wb = we == hipSuccess ? host_bad(h, n, tag) : n;
            const uint32_t tag2 = tag ^ 0x00F0F0F0u;
            for (uint32_t i = 0; i < n; ++i) h[i] = tag2 ^ (i * 2654435761u);
            uint32_t* dbad = nullptr;
            uint32_t rb = n;
            hipError_t re = hipMalloc(&dbad, 4);
            if (re == hipSuccess) {
                (void) hipMemset(dbad, 0, 4);
                hipLaunchKernelGGL(k_read, dim3(64), dim3(256), 0, 0, (const uint32_t*) d[via], n, tag2, dbad);
                re = hipDeviceSynchronize();
                if (re == hipSuccess) re = hipMemcpy(&rb, dbad, 4, hipMemcpyDeviceToHost);
                (void) hipFree(dbad);
            }
            std::printf("CASE %s device %zu via pointer-of-device %zu (%p): write %s bad %u/%u, read %s bad %u/%u\n", what, dev, via,
                        d[via], hipGetErrorString(we), wb, n, hipGetErrorString(re), rb, n);
            fails += (we != hipSuccess || wb != 0 || re != hipSuccess || rb != 0);
            (void) hipGetLastError();
        }
    return fails;
}

int main(int argc, char** argv) {
    const int reg_dev = argc > 1 ? std::atoi(argv[1]) : 0;   // the device current at registration (the leader's main device)
    int ndev = 0;
    HC(hipGetDeviceCount(&ndev));
    std::printf("devices %d, registration on device %d\n", ndev, reg_dev);
    const uint64_t bytes = 64ull << 20;   // 64 MiB, 64 KiB aligned regions as the hetero layout
    const uint32_t n = 12804u * 4u;      // one 4-row window hand-off (handoff_floats 12804)
    int fails = 0;

    // (1) the HeteroStage way: a named file mapping, registered once
    const std::string name = "Local\\strata-xprobe-mdev-" + std::to_string(GetCurrentProcessId());
    HANDLE map = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, (DWORD) bytes, name.c_str());
    auto* view = map ? (uint8_t*) MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, (size_t) bytes) : nullptr;
    if (view == nullptr) { std::printf("FAIL mapping %lu\n", GetLastError()); return 3; }
    HC(hipSetDevice(reg_dev));
    HC(hipHostRegister(view, (size_t) bytes, hipHostRegisterMapped | hipHostRegisterPortable));
    std::vector<void*> dmap((size_t) ndev, nullptr);
    for (int dev = 0; dev < ndev; ++dev) {
        HC(hipSetDevice(dev));
        const hipError_t e = hipHostGetDevicePointer(&dmap[(size_t) dev], view, 0);
        std::printf("MAP device %d: hipHostGetDevicePointer %s -> %p (host %p, %s)\n", dev, hipGetErrorString(e), dmap[(size_t) dev],
                    (void*) view, dmap[(size_t) dev] == (void*) view ? "equal" : "DIFFERENT");
        if (e != hipSuccess) { dmap[(size_t) dev] = nullptr; (void) hipGetLastError(); }
    }
    uint32_t* hreg = (uint32_t*) (view + (1u << 16));   // an offset region, as h2 in the hetero layout
    std::vector<void*> dreg((size_t) ndev, nullptr);
    for (int dev = 0; dev < ndev; ++dev)
        if (dmap[(size_t) dev]) dreg[(size_t) dev] = (uint8_t*) dmap[(size_t) dev] + (1u << 16);
    fails += probe("filemap-register", hreg, dreg, n);

    // (2) control: the engine's own layer-split allocation
    HC(hipSetDevice(reg_dev));
    uint32_t* ha = nullptr;
    HC(hipHostMalloc((void**) &ha, (size_t) n * 4, hipHostMallocMapped | hipHostMallocPortable));
    std::vector<void*> dall((size_t) ndev, nullptr);
    for (int dev = 0; dev < ndev; ++dev) {
        HC(hipSetDevice(dev));
        HC(hipHostGetDevicePointer(&dall[(size_t) dev], ha, 0));
        std::printf("ALLOC device %d: %p (host %p, %s)\n", dev, dall[(size_t) dev], (void*) ha, dall[(size_t) dev] == (void*) ha ? "equal" : "DIFFERENT");
    }
    fails += probe("hostalloc-control", ha, dall, n);
    std::printf("RESULT fails %d\n", fails);
    return fails ? 1 : 0;
}
