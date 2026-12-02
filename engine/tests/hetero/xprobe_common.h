// Cross-runtime transport probe (P0 native heterogeneous Strata, milestone M2): a HIP process (AMD R9700) and a CUDA
// process (RTX 3080 Ti) share one named Win32 file mapping, each registers it with ITS OWN runtime (hipHostRegister /
// cudaHostRegister, mapped), and they hand payloads back and forth with GPU-written sequence words - no host thread
// in the per-step loop, no vendor pointer crossing the process boundary.  Mirrors the engine's own mapped-flag pattern
// (verify_kernels.cu wait_flag_ge_kernel / handoff_publish_kernel): volatile spin + __threadfence_system, and the
// Windows TDR cap on every spin (a wait gives up after kSpinCapNs and marks an error word instead of hanging).
#pragma once
#include <cstdint>

namespace xprobe {
constexpr uint64_t kSlots = 8;                      // payload regions used round-robin (repeated slots)
constexpr uint64_t kPayloadMax = 8ull * 51216ull;   // 8 hand-off rows of Verifier::handoff_floats (12804 f32 = 51216 B)
constexpr uint64_t kCtrl = 4096;                    // control page
constexpr uint64_t kBytes = kCtrl + 2 * kSlots * kPayloadMax;
constexpr unsigned long long kSpinCapNs = 1'000'000'000ull;   // < 2 s WDDM TdrDelay

struct Ctrl {                       // one word per 64-byte line (no false sharing between writers)
    volatile uint32_t worker_ready;  uint32_t _p0[15];
    volatile uint32_t go;            uint32_t _p1[15];
    volatile uint32_t seq_a;         uint32_t _p2[15];   // written by the HIP GPU: payload i is in A's slot
    volatile uint32_t seq_b;         uint32_t _p3[15];   // written by the CUDA GPU: reply i is in B's slot
    volatile uint32_t err_a;         uint32_t _p4[15];   // HIP-side wait timeouts / verify mismatches
    volatile uint32_t err_b;         uint32_t _p5[15];   // CUDA-side wait timeouts
    volatile uint32_t phase;         uint32_t _p6[15];   // 1 = latency (64 B), 2 = DMA payload
    volatile uint32_t iters;         uint32_t _p7[15];
    volatile uint32_t bytes;         uint32_t _p8[15];
    volatile uint32_t worker_done;   uint32_t _p9[15];
    volatile double   worker_ms;     uint32_t _pa[14];
};
static_assert(sizeof(Ctrl) <= kCtrl, "control page");
__host__ __device__ inline uint64_t a_slot(uint64_t i) { return kCtrl + (i % kSlots) * kPayloadMax; }
__host__ __device__ inline uint64_t b_slot(uint64_t i) { return kCtrl + (kSlots + i % kSlots) * kPayloadMax; }
// the worker's transform of a payload word: verifiable, not the identity
__host__ __device__ inline uint32_t xform(uint32_t w, uint32_t i) { return (w ^ 0x9E3779B9u) + i; }
__host__ __device__ inline uint32_t pattern(uint64_t word, uint32_t i) { return (uint32_t) (word * 2654435761u) ^ i; }
// phases 5/6: 16-byte vector (uint4) mapped access - one PCIe request per 16 B instead of per 4 B
// phase 7: as 5, but ONE system fence per block (thread 0 after the block barrier) instead of one per thread
// phase 8: the engine split-overlap shape - a 1-thread wait kernel, then non-spinning multi-block copy kernels
constexpr uint32_t kPhases = 8;
}  // namespace xprobe
