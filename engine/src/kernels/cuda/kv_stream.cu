// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

// COPY (fuse-gdn, STRATA_FUSE_KVRESOLVE): the same block then copies the missed blocks itself (copy_kernel's bytes),
// so the copy needs no launch of its own and no block waits for another
template <bool COPY>
__device__ __forceinline__ void resolve_body(const KvStreamMap& m, const int32_t* __restrict__ ids,
                                             const int32_t* __restrict__ steps, int n_q, int cap, int page_size,
                                             const Runs& r) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // (#783, stuchapin909) most threads see none: skip the shared atomic
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
    if constexpr (COPY) {
        __syncthreads();   // the miss lists (phases 1-2) and the slots' table entries (phase 3) are written
        int per = 0;       // 16-byte units of one block: every run of it, run after run
        for (int a = 0; a < r.n; ++a) per += r.len[a] / 16;
        for (long long i = threadIdx.x; i < (long long) placed * per; i += RT) {
            const int k = (int) (i / per);
            int u = (int) (i - (long long) k * per), a = 0;
            while (u >= r.len[a] / 16) u -= r.len[a++] / 16;
            const long long b = m.miss_block[k], sl = m.miss_slot[k];
            reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a])[u] =
                reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a])[u];
        }
    }
}

// pr20 merge: upstream 0.2.20's callers (resolve_kernel, resolve_groups_kernel) use the plain form
__device__ __forceinline__ void resolve_body(const KvStreamMap& m, const int32_t* __restrict__ ids,
                                             const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    resolve_body<false>(m, ids, steps, n_q, cap, page_size, Runs{});
}

template <bool COPY = false>
__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap, int page_size,
                                                     Runs r = {}) {
    resolve_body<COPY>(m, ids, steps, n_q, cap, page_size, r);
}

// fuse-gdn (STRATA_FUSE_QSAWAVE): one block per row of a wave, each its own map (different slots' layers), the row's
// selection at ids + row * cap and its step at steps + row * kStepCount - the per-row resolve_kernel calls' work
struct ResolveRows {
    KvStreamMap m[KvResolveRows::kMax];
    Runs r[KvResolveRows::kMax];
    int row[KvResolveRows::kMax];
};
template <bool COPY>
__global__ void __launch_bounds__(RT) resolve_rows_kernel(ResolveRows rr, const int32_t* __restrict__ ids,
                                                          const int32_t* __restrict__ steps, int cap, int page_size) {
    const int z = blockIdx.x, row = rr.row[z];
    resolve_body<COPY>(rr.m[z], ids + (long long) row * cap, steps + (long long) row * kStepCount, 1, cap, page_size,
                       rr.r[z]);
}

// (pr20 merge: upstream's plain resolve_kernel is the fork's resolve_kernel<false> above)

// Lean per-kernel parameter structs to stay well within CUDA's 4 KB pass-by-value kernel argument limit.
struct KvResolveMapGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvResolveMapGroups) <= 2048, "sm_86 4KB kernel param limit");

struct KvCopyGroups {
    int32_t* ctl[kKvResolveMaxGroups];
    int32_t* miss_block[kKvResolveMaxGroups];
    int32_t* miss_slot[kKvResolveMaxGroups];
    Runs runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroups) <= 2048, "sm_86 4KB kernel param limit");

// One block per distinct streamed slot: resolves all ntok[g] contiguous rows of slot g in a single epoch.
__global__ void __launch_bounds__(RT) resolve_groups_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int cap, int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_body(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, page_size);
}

// One block-row per distinct streamed slot (blockIdx.y = g): copies that slot's missed blocks from host into VRAM.
__global__ void copy_groups_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const Runs r = cg.runs[g];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
__device__ __forceinline__ void copy_body(const KvStreamMap& m, const Runs& r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}
__global__ void copy_kernel(KvStreamMap m, Runs r) { copy_body(m, r); }
// the rows' copies: blockIdx.y = the row (its map and runs), blockIdx.x as copy_kernel's
__global__ void copy_rows_kernel(ResolveRows rr) { copy_body(rr.m[blockIdx.y], rr.r[blockIdx.y]); }

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    kv_stream_resolve_with(m, slots, host, fmt, ids, steps, n_q, cap, s, stream, kv_stream_fuse_copy_on());
}

bool kv_stream_fuse_copy_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_FUSE_KVRESOLVE"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

void kv_stream_resolve_with(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                            const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                            void* stream, bool fused_copy) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    if (fused_copy) {
        resolve_kernel<true><<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size,
                                                                  runs_of(slots, host, fmt, s));
        check("resolve + copy");
        return;
    }
    resolve_kernel<<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check("resolve");
    copy_kernel<<<96, 128, 0, (cudaStream_t) stream>>>(m, runs_of(slots, host, fmt, s));
    check("copy");
}

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxGroups) {
        std::fprintf(stderr, "kv_stream_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxGroups);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    KvResolveMapGroups mg{};
    KvCopyGroups cg{};
    mg.ng = cg.ng = g.ng;
    for (int i = 0; i < g.ng; ++i) {
        if (g.ntok[i] < 1 || g.map[i].n_slots < RT || !g.map[i].page_table || !g.map[i].ctl) {
            std::fprintf(stderr, "kv_stream_resolve_groups: invalid group %d (ntok=%d, n_slots=%lld)\n", i, g.ntok[i],
                         (long long) g.map[i].n_slots);
            std::exit(1);
        }
        // Hard invariant: every group MUST target a physically distinct KvStreamMap so CTAs never race on one map.
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.map[i].ctl == g.map[j].ctl) {
                std::fprintf(stderr, "kv_stream_resolve_groups: duplicate KvStreamMap between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
        mg.map[i] = g.map[i];
        mg.first[i] = g.first[i];
        mg.ntok[i] = g.ntok[i];
        cg.ctl[i] = g.map[i].ctl;
        cg.miss_block[i] = g.map[i].miss_block;
        cg.miss_slot[i] = g.map[i].miss_slot;
        cg.runs[i] = runs_of(g.slots[i], g.host[i], g.fmt[i], s);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    resolve_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
    check("resolve groups");
    const unsigned copy_x = g.ng <= 1 ? 96u : (g.ng == 2 ? 48u : 32u);
    copy_groups_kernel<<<dim3(copy_x, (unsigned) g.ng), 128, 0, cs>>>(cg);
    check("copy groups");
}
void kv_stream_resolve_rows(const KvResolveRows& rows, int fmt, const int32_t* ids, const int32_t* steps, int64_t cap,
                            const QsaShapes& s, void* stream, bool fused_copy) {
    if (rows.n <= 0) return;
    if (rows.n > KvResolveRows::kMax) {
        std::fprintf(stderr, "kv_stream: kv_stream_resolve_rows: %d rows (at most %d)\n", rows.n, KvResolveRows::kMax);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    ResolveRows rr{};
    for (int z = 0; z < rows.n; ++z) {
        if (rows.m[z].n_slots < RT) {   // as kv_stream_resolve
            std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d)\n", (long long) rows.m[z].n_slots, RT);
            std::exit(1);
        }
        for (int y = 0; y < z; ++y)
            if (rows.m[y].ctl == rows.m[z].ctl) {   // one map twice: the calls would race (the rows' order matters)
                std::fprintf(stderr, "kv_stream: kv_stream_resolve_rows: rows %d and %d share a map\n", y, z);
                std::exit(1);
            }
        rr.m[z] = rows.m[z];
        rr.r[z] = runs_of(rows.slots[z], rows.host[z], fmt, s);
        rr.row[z] = rows.row[z];
    }
    if (fused_copy) {
        resolve_rows_kernel<true><<<rows.n, RT, 0, (cudaStream_t) stream>>>(rr, ids, steps, (int) cap, (int) s.page_size);
        check("resolve rows + copy");
        return;
    }
    resolve_rows_kernel<false><<<rows.n, RT, 0, (cudaStream_t) stream>>>(rr, ids, steps, (int) cap, (int) s.page_size);
    check("resolve rows");
    copy_rows_kernel<<<dim3(96, rows.n), 128, 0, (cudaStream_t) stream>>>(rr);
    check("copy rows");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (cudaMemcpyAsync(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]), cudaMemcpyDefault,
                            (cudaStream_t) stream) != cudaSuccess)
            check("stage");
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
    for (int a = 0; a < r.n; ++a)
        if (cudaMemcpyAsync((void*) (r.src[a] + b0 * r.len[a]), r.dst[a] + b0 * r.len[a], (size_t) ((b1 - b0) * r.len[a]),
                            cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
            check("unstage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}

}  // namespace strata::kernels
