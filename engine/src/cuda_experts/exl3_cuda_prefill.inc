// src/cuda_experts/exl3_cuda_prefill.inc - included at the end of exl3_cuda_experts.cu.
//
// The prompt path's routed experts on the NVIDIA card: for a layer of a prompt chunk the AMD engine hands over the
// chunk's fp16 rows (the MoE input `mixed_h`, T x H), the experts this card holds that the AMD caches do not, and each
// of their rows' token; the card returns each row's UNWEIGHTED FFN output (fp16, the row order given), which the AMD
// side writes into the rows its own combine reads - routing weights, combine order and expert ids stay the AMD engine's.
//
// Arithmetic = the AMD prompt kernels' (exl3_moe_prefill_group, src/kernels/cuda/exl3_fused.cu):
//   xr = f16(H128(f16(x) * suh)) per row and role;  z = xr . W_hat on tensor cores (fp16 x fp16 -> f32);
//   g = H128(z_g) * svh_g, u = H128(z_u) * svh_u, h = f16(silu(g) * u), hr = f16(H128(h * suh_d));
//   y = H128(hr . W_hat_d) * svh_d  -> f16
// W_hat tiles are decoded from the canonical blob (tensor_core_perm, mul1, K = 4) into shared memory as 16 x 16 fp16
// (exact codebook values), then loaded as WMMA B fragments.  A workgroup: 64 rows of one expert x 128 output columns,
// 8 warps (one 16-column tile each); the A rows of a 128-k chunk are staged in shared memory once for the 8 warps.
#include <mma.h>

namespace {
using namespace nvcuda;

constexpr int kPfRows = 64;        // rows a workgroup
constexpr int kPfApitch = 136;     // A row pitch in shared memory (halves)

__device__ __forceinline__ void fwht128_lanes(float (&x)[4], int lane) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float o = __shfl_xor_sync(0xffffffffu, x[q], h);
            x[q] = (lane & h) ? (o - x[q]) : (x[q] + o);
        }
    }
    const float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
    x[0] = a0 + a2; x[2] = a0 - a2; x[1] = a1 + a3; x[3] = a1 - a3;
#pragma unroll
    for (int q = 0; q < 4; ++q) x[q] *= kHadScale;
}
__device__ __forceinline__ uint16_t f16bits(float v) { return __half_as_ushort(__float2half_rn(v)); }

// a warp decodes tile (tk, tn) of a K = 4 trellis into bt[16][16] (row k, column n), the exact fp16 codebook values
__device__ __forceinline__ void decode_tile_k4(const uint16_t* trellis, int nj, int tk, int tn, int lane, __half* bt) {
    constexpr int K = 4, W16 = 16 * K, NW = 8 * K, RING = 256 * K;
    constexpr int NL = lane_words(K);
    const int s = (8 * lane + 1) * K - 16 + RING, iF = s >> 5;
    const uint32_t* p32 = (const uint32_t*) (trellis + ((size_t) tk * nj + tn) * W16);
    uint32_t wv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) wv[q] = q < NL ? p32[(iF + q) % NW] : 0u;
    const uint64_t hi = ((uint64_t) wv[0] << 32) | wv[1], lo = ((uint64_t) wv[2] << 32) | wv[3];
    const int r0 = (lane & 3) * 2, c0 = lane >> 2;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        float va, vb;
        dec2(window_at(hi, lo, s + j * K - 32 * iF), window_at(hi, lo, s + (j + 1) * K - 32 * iF), va, vb);
        const int dr[4] = {0, 1, 8, 9};
        bt[(r0 + dr[j & 3]) * 16 + c0 + 8 * (j >> 2)] = __float2half_rn(va);
        bt[(r0 + dr[(j + 1) & 3]) * 16 + c0 + 8 * ((j + 1) >> 2)] = __float2half_rn(vb);
    }
}

struct PfArgs {
    const uint8_t* cache;   // the slot cache
    uint64_t stride;
    const int32_t* g_slot;  // [groups]
    const int32_t* g_rb0;   // [groups + 1]: row-block prefix
    const int32_t* g_row0;  // [groups + 1]: row prefix (rows of group g: [g_row0[g], g_row0[g+1]))
    const int32_t* row_tok; // [rows]
    int groups;
    uint32_t tr[3], su[3], sv[3];
    int H, FF;
    int rb_base;            // this launch's first row block (a call runs in parts)
    int scratch_row0;       // first logical row of the current reusable scratch tile
};
__device__ __forceinline__ void pf_block(const PfArgs& a, int rb, int& g, int& r0, int& nrow) {
    int lo = 0, hi = a.groups - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (a.g_rb0[mid] <= rb) lo = mid; else hi = mid - 1; }
    g = lo;
    r0 = a.g_row0[g] + (rb - a.g_rb0[g]) * kPfRows;
    nrow = min(kPfRows, a.g_row0[g + 1] - r0);
}

// xr[row][role][H] = f16(H128(f16(x[tok]) * suh_role)), natural order
__global__ void __launch_bounds__(256) pf_prep(PfArgs a, const uint16_t* x16, uint16_t* xr) {
    int g, r0, nrow;
    pf_block(a, blockIdx.x + a.rb_base, g, r0, nrow);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NC = a.H / 128, role = blockIdx.y / NC, c = blockIdx.y % NC;
    const uint8_t* blob = a.cache + (uint64_t) a.g_slot[g] * a.stride;
    const uint16_t* su = (const uint16_t*) (blob + a.su[role]) + c * 128;
    float sv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) sv[q] = h16(su[lane + 32 * q]);
    for (int row = wave; row < nrow; row += 8) {
        const uint16_t* x = x16 + (size_t) a.row_tok[r0 + row] * a.H + c * 128;
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = h16(x[lane + 32 * q]) * sv[q];
        fwht128_lanes(v, lane);
        uint16_t* dst = xr + ((size_t) (r0 - a.scratch_row0 + row) * 2 + role) * a.H + c * 128;
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[lane + 32 * q] = f16bits(v[q]);
    }
}

// one role's K loop: the warp's tile column tn, the block's 64 rows; A chunks (64 x 128) staged in shared memory
__device__ __forceinline__ void pf_kloop(const uint16_t* trellis, int ki, int nj, int tn, const uint16_t* arow, size_t astride,
                                         int r0, int nrow, __half* astage, __half* bt,
                                         wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&acc)[4]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) wmma::fill_fragment(acc[mb], 0.0f);
    const int t = threadIdx.x, lrow = t >> 2, seg = t & 3;
    const bool live = lrow < nrow;
    const uint16_t* gsrc = arow + (size_t) (r0 + (live ? lrow : 0)) * astride + seg * 32;
    const int nmb = (nrow + 15) >> 4;
    for (int c = 0; c < ki / 8; ++c) {
        uint4 pre[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) pre[i] = live ? *(const uint4*) (gsrc + c * 128 + i * 8) : make_uint4(0, 0, 0, 0);
        __syncthreads();   // the previous chunk's reads are done
#pragma unroll
        for (int i = 0; i < 4; ++i) *(uint4*) (astage + lrow * kPfApitch + seg * 32 + i * 8) = pre[i];
        __syncthreads();
#pragma unroll 1
        for (int kk = 0; kk < 8; ++kk) {
            decode_tile_k4(trellis, nj, c * 8 + kk, tn, lane, bt);
            __syncwarp();
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
            wmma::load_matrix_sync(bf, bt, 16);
#pragma unroll
            for (int mb = 0; mb < 4; ++mb) {
                if (mb >= nmb) break;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
                wmma::load_matrix_sync(af, astage + (mb * 16) * kPfApitch + kk * 16, kPfApitch);
                wmma::mma_sync(acc[mb], af, bf, acc[mb]);
            }
            __syncwarp();
        }
    }
    __syncthreads();   // the stage is free (the caller reuses the shared memory)
}

constexpr int kPfSmem = 64 * kPfApitch * 2;   // 17408 B: A stage; zs (64 x 128 f32 = 32 KB) shares the block below
struct alignas(32) PfShared {
    union { __half astage[64 * kPfApitch]; float zs[64][128]; } u;
    __half bt[8][256];
};

// one K pass for both roles: gate and up share the chunk loop and its two barriers; each role keeps its own
// accumulator set and its decoded B tile is produced in the same order as the production loop (decode -> sync ->
// load bf -> mma, per role, same chunk and kk order).
__device__ __forceinline__ void pf_kloop_gu2(const uint16_t* tg, const uint16_t* tu, int ki, int nj, int tn,
                                             const uint16_t* arow_g, const uint16_t* arow_u, size_t astride,
                                             int r0, int nrow, __half* astage_g, __half* astage_u, __half* bt,
                                             wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&accg)[4],
                                             wmma::fragment<wmma::accumulator, 16, 16, 16, float> (&accu)[4]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) { wmma::fill_fragment(accg[mb], 0.0f); wmma::fill_fragment(accu[mb], 0.0f); }
    const int t = threadIdx.x, lrow = t >> 2, seg = t & 3;
    const bool live = lrow < nrow;
    const uint16_t* gsg = arow_g + (size_t) (r0 + (live ? lrow : 0)) * astride + seg * 32;
    const uint16_t* gsu = arow_u + (size_t) (r0 + (live ? lrow : 0)) * astride + seg * 32;
    const int nmb = (nrow + 15) >> 4;
    for (int c = 0; c < ki / 8; ++c) {
        uint4 preg[4], preu[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            preg[i] = live ? *(const uint4*) (gsg + c * 128 + i * 8) : make_uint4(0, 0, 0, 0);
            preu[i] = live ? *(const uint4*) (gsu + c * 128 + i * 8) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();   // the previous chunk's reads are done
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *(uint4*) (astage_g + lrow * kPfApitch + seg * 32 + i * 8) = preg[i];
            *(uint4*) (astage_u + lrow * kPfApitch + seg * 32 + i * 8) = preu[i];
        }
        __syncthreads();
#pragma unroll 1
        for (int kk = 0; kk < 8; ++kk) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
            decode_tile_k4(tg, nj, c * 8 + kk, tn, lane, bt);
            __syncwarp();
            wmma::load_matrix_sync(bf, bt, 16);
#pragma unroll
            for (int mb = 0; mb < 4; ++mb) {
                if (mb >= nmb) break;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
                wmma::load_matrix_sync(af, astage_g + (mb * 16) * kPfApitch + kk * 16, kPfApitch);
                wmma::mma_sync(accg[mb], af, bf, accg[mb]);
            }
            __syncwarp();
            decode_tile_k4(tu, nj, c * 8 + kk, tn, lane, bt);
            __syncwarp();
            wmma::load_matrix_sync(bf, bt, 16);
#pragma unroll
            for (int mb = 0; mb < 4; ++mb) {
                if (mb >= nmb) break;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
                wmma::load_matrix_sync(af, astage_u + (mb * 16) * kPfApitch + kk * 16, kPfApitch);
                wmma::mma_sync(accu[mb], af, bf, accu[mb]);
            }
            __syncwarp();
        }
    }
    __syncthreads();   // the stage is free (the caller reuses the shared memory)
}

constexpr int kPfSmem2 = 2 * 64 * kPfApitch * 2;   // 34816 B: both roles' A stage
struct alignas(32) PfShared2 {
    union { struct { __half ag[64 * kPfApitch]; __half au[64 * kPfApitch]; } s; __half astage[64 * kPfApitch * 2]; float zs[64][128]; } u;
    __half bt[8][256];
};

__global__ void __launch_bounds__(256) pf_gu(PfArgs a, const uint16_t* xr, uint16_t* hr) {
    __shared__ PfShared2 sm;
    int g, r0, nrow;
    pf_block(a, blockIdx.y + a.rb_base, g, r0, nrow);
    const int cb = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int H = a.H, FF = a.FF, ki = H / 16, nj = FF / 16, tn = cb * 8 + wave;
    const uint8_t* blob = a.cache + (uint64_t) a.g_slot[g] * a.stride;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accg[4], accu[4];
    float sgr[8][4];
    // gate + up in one K pass (same chunk order, same per-role decode/mma order)
    pf_kloop_gu2((const uint16_t*) (blob + a.tr[0]), (const uint16_t*) (blob + a.tr[1]), ki, nj, tn,
                 xr, xr + H, (size_t) 2 * H, r0 - a.scratch_row0, nrow, sm.u.s.ag, sm.u.s.au, sm.bt[wave], accg, accu);
    // epilogue exactly as the production kernel: gate zs -> silu into registers -> up zs -> combine
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) wmma::store_matrix_sync(&sm.u.zs[mb * 16][wave * 16], accg[mb], 128, wmma::mem_row_major);
    __syncthreads();
    const uint16_t* svg = (const uint16_t*) (blob + a.sv[0]) + cb * 128;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int row = wave + 8 * k;
        if (row >= nrow) break;
        float gv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) gv[q] = sm.u.zs[row][lane + 32 * q];
        fwht128_lanes(gv, lane);
#pragma unroll
        for (int q = 0; q < 4; ++q) { const float x = gv[q] * h16(svg[lane + 32 * q]); sgr[k][q] = x / (1.0f + expf(-x)); }
    }
    __syncthreads();
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) wmma::store_matrix_sync(&sm.u.zs[mb * 16][wave * 16], accu[mb], 128, wmma::mem_row_major);
    __syncthreads();
    const uint16_t* svu = (const uint16_t*) (blob + a.sv[1]) + cb * 128;
    const uint16_t* sud = (const uint16_t*) (blob + a.su[2]) + cb * 128;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int row = wave + 8 * k;
        if (row >= nrow) break;
        float u[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) u[q] = sm.u.zs[row][lane + 32 * q];
        fwht128_lanes(u, lane);
        float d[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int cc = lane + 32 * q;
            const float hv = half_round(sgr[k][q] * (u[q] * h16(svu[cc])));
            d[q] = hv * h16(sud[cc]);
        }
        fwht128_lanes(d, lane);
        uint16_t* dst = hr + (size_t) (r0 - a.scratch_row0 + row) * FF + cb * 128;
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[lane + 32 * q] = f16bits(d[q]);
    }
}

__global__ void __launch_bounds__(256) pf_down(PfArgs a, const uint16_t* hr, uint16_t* y16) {
    __shared__ PfShared sm;
    int g, r0, nrow;
    pf_block(a, blockIdx.y + a.rb_base, g, r0, nrow);
    const int cb = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int H = a.H, FF = a.FF, ki = FF / 16, nj = H / 16, tn = cb * 8 + wave;
    const uint8_t* blob = a.cache + (uint64_t) a.g_slot[g] * a.stride;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
    pf_kloop((const uint16_t*) (blob + a.tr[2]), ki, nj, tn, hr, (size_t) FF, r0 - a.scratch_row0, nrow, sm.u.astage, sm.bt[wave], acc);
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) wmma::store_matrix_sync(&sm.u.zs[mb * 16][wave * 16], acc[mb], 128, wmma::mem_row_major);
    __syncthreads();
    const uint16_t* svd = (const uint16_t*) (blob + a.sv[2]) + cb * 128;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int row = wave + 8 * k;
        if (row >= nrow) break;
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = sm.u.zs[row][lane + 32 * q];
        fwht128_lanes(v, lane);
        uint16_t* dst = y16 + (size_t) (r0 + row) * H + cb * 128;
#pragma unroll
        for (int q = 0; q < 4; ++q) dst[lane + 32 * q] = f16bits(v[q] * h16(svd[lane + 32 * q]));
    }
}

// one prompt context per AMD stage: its own stream, device buffers and (direct use) pinned host buffers
struct PfState {
    int max_tokens = 0, max_rows = 0, max_groups = 0;
    int scratch_rows = 0;
    uint16_t *d_x = nullptr, *d_xr = nullptr, *d_hr = nullptr, *d_y = nullptr;
    int32_t* d_meta = nullptr;
    int32_t* h_meta = nullptr;   // pinned [g_slot | g_row0 | row_tok | g_rb0] staging
    void* h_buf = nullptr;       // sce_pf_buffers (direct use): pinned meta | x16 | y16
    cudaStream_t st = nullptr, st2 = nullptr, st3 = nullptr;   // st2: the y copies behind each part; st3: the x copies ahead of it
    cudaEvent_t part_ev[8] = {}, x_ev[8] = {};
    cudaEvent_t done = nullptr, t0 = nullptr, t1 = nullptr, ta = nullptr, tb = nullptr;
    bool pending = false;
    int valid_x_tokens = 0, pending_tokens = 0;
    bool failed = false;  // a stream could not be drained; do not reuse this context
    double last_h2d = 0, last_kern = 0, last_d2h = 0;
};
constexpr int kPfCtx = 2;
PfState* pf_of(Engine* g, int ctx);
size_t pf_meta_ints(int max_rows, int max_groups) { return (size_t) 2 * max_groups + 1 + (size_t) max_rows; }
size_t pf_round(size_t b) { return (b + 65535) & ~(size_t) 65535; }
}  // namespace

extern "C" {

// the prompt path's capacity for context ctx: device buffers once (tokens a call, rows a call, groups a call)
SCE_API int sce_pf_init(void* h, int ctx, int max_tokens, int max_rows, int max_groups) {
    Engine* g = (Engine*) h;
    if (!g || ctx < 0 || ctx >= kPfCtx || max_tokens <= 0 || max_rows <= 0 || max_groups <= 0) return 0;
    PfState* p = pf_of(g, ctx);
    if (p->failed) return 0;
    if (p->max_tokens >= max_tokens && p->max_rows >= max_rows && p->max_groups >= max_groups) return 1;
    if (p->pending) return 0;
    cudaSetDevice(g->dev);
    if (!p->st) {
        if (cudaStreamCreateWithFlags(&p->st, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&p->st2, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&p->st3, cudaStreamNonBlocking) != cudaSuccess) return 0;
        for (auto& e : p->part_ev) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
        for (auto& e : p->x_ev) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&p->done, cudaEventDisableTiming | cudaEventBlockingSync);   // no spinning core while the AMD side decodes
        cudaEventCreate(&p->t0); cudaEventCreate(&p->t1); cudaEventCreate(&p->ta); cudaEventCreate(&p->tb);
    }
    cudaStreamSynchronize(p->st);
    cudaFree(p->d_x); cudaFree(p->d_xr); cudaFree(p->d_hr); cudaFree(p->d_y); cudaFree(p->d_meta); cudaFreeHost(p->h_meta);
    cudaFreeHost(p->h_buf);
    p->valid_x_tokens = 0;
    p->d_x = p->d_xr = p->d_hr = p->d_y = nullptr; p->d_meta = p->h_meta = nullptr; p->h_buf = nullptr;
    const int H = g->d.H, FF = g->d.FF;
    const size_t mi = pf_meta_ints(max_rows, max_groups) + (size_t) max_groups + 1;
    // Opt-in: only xr/hr are tiled. x reuse and the disjoint y slices for overlapping D2H stay unchanged.
    const char* cap_env = std::getenv("STRATA_EXL3_CUDA_PF_SCRATCH_ROWS");
    const int requested = cap_env ? std::atoi(cap_env) : 0;
    const int scratch_rows = requested > 0 ? std::min(max_rows, std::max(kPfRows, requested)) : max_rows;
    if (cudaMalloc(&p->d_x, (size_t) max_tokens * H * 2) != cudaSuccess || cudaMalloc(&p->d_xr, (size_t) scratch_rows * 2 * H * 2) != cudaSuccess ||
        cudaMalloc(&p->d_hr, (size_t) scratch_rows * FF * 2) != cudaSuccess || cudaMalloc(&p->d_y, (size_t) max_rows * H * 2) != cudaSuccess ||
        cudaMalloc(&p->d_meta, mi * 4) != cudaSuccess || cudaHostAlloc((void**) &p->h_meta, mi * 4, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(p->d_x); cudaFree(p->d_xr); cudaFree(p->d_hr); cudaFree(p->d_y); cudaFree(p->d_meta); cudaFreeHost(p->h_meta);
        p->d_x = p->d_xr = p->d_hr = p->d_y = nullptr; p->d_meta = p->h_meta = nullptr;
        p->max_tokens = p->max_rows = p->max_groups = p->scratch_rows = 0;
        return 0;
    }
    p->max_tokens = max_tokens; p->max_rows = max_rows; p->max_groups = max_groups; p->scratch_rows = scratch_rows;
    if (scratch_rows < max_rows)
        std::fprintf(stderr, "sce prefill: ctx %d scratch rows %d/%d, saved %zu bytes\n", ctx, scratch_rows, max_rows,
            (size_t)(max_rows - scratch_rows) * (2 * H + FF) * sizeof(uint16_t));
    return 1;
}

// pin host memory the prompt path copies from / to (the worker's shared-memory view); idempotent per range
SCE_API int sce_pf_register(void* h, void* host, uint64_t bytes) {
    Engine* g = (Engine*) h;
    if (!g || !host || !bytes) return 0;
    cudaSetDevice(g->dev);
    const cudaError_t e = cudaHostRegister(host, (size_t) bytes, cudaHostRegisterPortable);
    if (e == cudaErrorHostMemoryAlreadyRegistered) { cudaGetLastError(); return 1; }
    return e == cudaSuccess;
}

// direct use (no worker): pinned host buffers of context ctx, sized by sce_pf_init
SCE_API int sce_pf_buffers(void* h, int ctx, int32_t** meta, uint16_t** x16, uint16_t** y16) {
    Engine* g = (Engine*) h;
    if (!g || ctx < 0 || ctx >= kPfCtx) return 0;
    PfState* p = pf_of(g, ctx);
    if (!p->max_tokens) return 0;
    const int H = g->d.H;
    const size_t bm = pf_round(pf_meta_ints(p->max_rows, p->max_groups) * 4), bx = pf_round((size_t) p->max_tokens * H * 2),
                 by = pf_round((size_t) p->max_rows * H * 2);
    if (!p->h_buf) {
        cudaSetDevice(g->dev);
        if (cudaHostAlloc(&p->h_buf, bm + bx + by, cudaHostAllocPortable) != cudaSuccess) { cudaGetLastError(); p->h_buf = nullptr; return 0; }
    }
    uint8_t* b = (uint8_t*) p->h_buf;
    if (meta) *meta = (int32_t*) b;
    if (x16) *x16 = (uint16_t*) (b + bm);
    if (y16) *y16 = (uint16_t*) (b + bm + bx);
    return 1;
}

// meta (int32): g_slot[groups], g_row0[groups + 1], row_tok[rows];  x16: [tokens][H] fp16;  y16: [rows][H] fp16 out.
// tokens < 0: the previous call's x16 (|tokens| rows) is still on the card - not copied again.
// Asynchronous; sce_pf_wait returns when y16 holds every row.
SCE_API int sce_pf_launch(void* h, int ctx, int tokens, int groups, int rows, const int32_t* meta, const uint16_t* x16, uint16_t* y16) {
    Engine* g = (Engine*) h;
    if (!g || ctx < 0 || ctx >= kPfCtx) return 0;
    PfState* p = pf_of(g, ctx);
    const bool reuse_x = tokens < 0;
    if (p->failed || tokens < -p->max_tokens) return 0;  // also excludes INT_MIN before negation
    if (reuse_x) tokens = -tokens;
    if (reuse_x && tokens != p->valid_x_tokens) return 0;
    if (p->pending || tokens <= 0 || tokens > p->max_tokens || groups <= 0 || groups > p->max_groups || rows <= 0 ||
        rows > p->max_rows || !meta || (!reuse_x && !x16) || !y16)
        return 0;
    const int32_t* g_slot = meta;
    const int32_t* g_row0 = meta + groups;
    const int32_t* row_tok = meta + 2 * groups + 1;
    if (g_row0[0] != 0 || g_row0[groups] != rows) return 0;
    for (int i = 0; i < groups; ++i)
        if (g_slot[i] < 0 || g_slot[i] >= g->slots || g_row0[i + 1] <= g_row0[i]) return 0;
    for (int r = 0; r < rows; ++r) if (row_tok[r] < 0 || row_tok[r] >= tokens) return 0;
    if (cudaSetDevice(g->dev) != cudaSuccess) return 0;
    // On a partial enqueue failure, the caller may immediately reuse its pinned input/output
    // buffers. Drain all three streams before returning, and discard the resident x on failure.
    auto fail = [&]() -> int {
        p->valid_x_tokens = p->pending_tokens = 0;
        p->pending = false;
        const cudaError_t a = cudaStreamSynchronize(p->st3);
        const cudaError_t b = cudaStreamSynchronize(p->st);
        const cudaError_t c = cudaStreamSynchronize(p->st2);
        p->failed = a != cudaSuccess || b != cudaSuccess || c != cudaSuccess;
        (void) cudaGetLastError();
        return 0;
    };
    if (!reuse_x) p->valid_x_tokens = 0;
    // [g_slot | g_row0 | row_tok | g_rb0] through the pinned staging block
    const size_t base = (size_t) 2 * groups + 1 + rows;
    std::memcpy(p->h_meta, meta, base * 4);
    int32_t* rb0 = p->h_meta + base;
    rb0[0] = 0;
    for (int i = 0; i < groups; ++i) rb0[i + 1] = rb0[i] + (g_row0[i + 1] - g_row0[i] + kPfRows - 1) / kPfRows;
    const int nrb = rb0[groups];
    const int H = g->d.H, FF = g->d.FF;
    if (cudaEventRecord(p->ta, p->st) != cudaSuccess) return fail();
    if (cudaMemcpyAsync(p->d_meta, p->h_meta, (base + groups + 1) * 4, cudaMemcpyHostToDevice, p->st) != cudaSuccess) return fail();
    // STRATA_EXL3_CUDA_PF_XPARTS=1 (opt-in): x goes up per part on st3 (a part needs the tokens up to its rows' largest
    // index; the caller numbers them in first-use order).  Measured P7: slower in the engine (30K 3707 -> 3633 tok/s,
    // the card's thread 31.5 -> 36.7 s) - many small copies and cross-stream waits; the default sends x at once.
    static const bool xparts = [] { const char* v = std::getenv("STRATA_EXL3_CUDA_PF_XPARTS"); return v && v[0] == '1'; }();
    if (!reuse_x && !xparts && cudaMemcpyAsync(p->d_x, x16, (size_t) tokens * H * 2, cudaMemcpyHostToDevice, p->st) != cudaSuccess) return fail();
    if (cudaEventRecord(p->t0, p->st) != cudaSuccess) return fail();   // kernel span only (copies excluded)
    PfArgs a{};
    a.cache = g->cache; a.stride = g->stride; a.groups = groups;
    a.g_slot = p->d_meta; a.g_row0 = p->d_meta + groups; a.row_tok = p->d_meta + 2 * groups + 1;
    a.g_rb0 = p->d_meta + base;
    for (int r = 0; r < 3; ++r) { a.tr[r] = g->d.tr[r]; a.su[r] = g->d.su[r]; a.sv[r] = g->d.sv[r]; }
    a.H = H; a.FF = FF;
    // STRATA_EXL3_CUDA_PF_PARTS (default 4): the row blocks in parts; a part's y rows go back on st2 while the next
    // part computes (the link's D2H direction is idle during the kernels otherwise).  Same kernels, same rows.
    static const int parts_env = [] { const char* v = std::getenv("STRATA_EXL3_CUDA_PF_PARTS"); return v ? std::max(1, std::min(8, std::atoi(v))) : 4; }();
    const int parts = nrb >= 2 * parts_env ? parts_env : 1;
    auto row_of = [&](int rb) -> int {   // first row of row block rb (rows for rb == nrb)
        if (rb >= nrb) return rows;
        int g = 0;
        while (g + 1 < groups && rb0[g + 1] <= rb) ++g;
        return g_row0[g] + (rb - rb0[g]) * kPfRows;
    };
    int x_sent = 0;
    for (int q = 0; q < parts; ++q) {
        const int b0 = (int) ((long long) nrb * q / parts), b1 = (int) ((long long) nrb * (q + 1) / parts);
        if (b1 <= b0) continue;
        const int r0 = row_of(b0), r1 = row_of(b1);
        if (!reuse_x && xparts) {
            int need = x_sent;
            for (int r = r0; r < r1; ++r) need = std::max(need, row_tok[r] + 1);
            if (q == parts - 1) need = tokens;
            if (need > x_sent) {
                if (cudaStreamWaitEvent(p->st3, p->ta, 0) != cudaSuccess ||
                    cudaMemcpyAsync(p->d_x + (size_t) x_sent * H, x16 + (size_t) x_sent * H, (size_t) (need - x_sent) * H * 2,
                                    cudaMemcpyHostToDevice, p->st3) != cudaSuccess)
                    return fail();
                x_sent = need;
            }
            if (cudaEventRecord(p->x_ev[q], p->st3) != cudaSuccess ||
                cudaStreamWaitEvent(p->st, p->x_ev[q], 0) != cudaSuccess) return fail();
        }
        // A tile uses a contiguous interval of whole row blocks. Kernels remain in order on st;
        // only xr/hr are recycled, so st2 can still copy the previous part's globally indexed y.
        for (int begin = b0; begin < b1;) {
            int end = b1;
            a.rb_base = begin;
            a.scratch_row0 = p->scratch_rows >= p->max_rows ? 0 : row_of(begin);
            if (row_of(end) - a.scratch_row0 > p->scratch_rows) {
                int lo = begin + 1, hi = end;
                while (lo < hi) {
                    const int mid = lo + (hi - lo + 1) / 2;
                    if (row_of(mid) - a.scratch_row0 <= p->scratch_rows) lo = mid;
                    else hi = mid - 1;
                }
                end = lo;
                if (row_of(end) - a.scratch_row0 > p->scratch_rows) return fail();
            }
            pf_prep<<<dim3(end - begin, 2 * (H / 128)), 256, 0, p->st>>>(a, p->d_x, p->d_xr);
            if (cudaPeekAtLastError() != cudaSuccess) return fail();
            pf_gu<<<dim3(FF / 128, end - begin), 256, 0, p->st>>>(a, p->d_xr, p->d_hr);
            if (cudaPeekAtLastError() != cudaSuccess) return fail();
            pf_down<<<dim3(H / 128, end - begin), 256, 0, p->st>>>(a, p->d_hr, p->d_y);
            if (cudaPeekAtLastError() != cudaSuccess) return fail();
            begin = end;
        }
        if (cudaEventRecord(p->part_ev[q], p->st) != cudaSuccess) return fail();
        if (cudaStreamWaitEvent(p->st2, p->part_ev[q], 0) != cudaSuccess ||
            cudaMemcpyAsync(y16 + (size_t) r0 * H, p->d_y + (size_t) r0 * H, (size_t) (r1 - r0) * H * 2, cudaMemcpyDeviceToHost, p->st2) != cudaSuccess)
            return fail();
    }
    if (cudaEventRecord(p->t1, p->st) != cudaSuccess ||
        cudaEventRecord(p->tb, p->st2) != cudaSuccess ||
        cudaEventRecord(p->done, p->st2) != cudaSuccess) return fail();
    p->pending_tokens = tokens;
    p->pending = true;
    return 1;
}

SCE_API int sce_pf_wait(void* h, int ctx, double* ms) {
    Engine* g = (Engine*) h;
    if (!g || ctx < 0 || ctx >= kPfCtx) return 0;
    PfState* p = pf_of(g, ctx);
    if (!p->pending) return 0;
    if (cudaSetDevice(g->dev) != cudaSuccess) return 0;
    p->pending = false;
    if (cudaEventSynchronize(p->done) != cudaSuccess) {
        p->valid_x_tokens = p->pending_tokens = 0;
        const cudaError_t a = cudaStreamSynchronize(p->st3);
        const cudaError_t b = cudaStreamSynchronize(p->st);
        const cudaError_t c = cudaStreamSynchronize(p->st2);
        p->failed = a != cudaSuccess || b != cudaSuccess || c != cudaSuccess;
        (void) cudaGetLastError();
        return 0;
    }
    p->valid_x_tokens = p->pending_tokens;
    p->pending_tokens = 0;
    float f0 = 0, f1 = 0, f2 = 0;
    cudaEventElapsedTime(&f0, p->ta, p->t0); cudaEventElapsedTime(&f1, p->t0, p->t1); cudaEventElapsedTime(&f2, p->t1, p->tb);
    p->last_h2d = f0; p->last_kern = f1; p->last_d2h = f2;
    if (ms) *ms = f1;
    return 1;
}

// the last finished call of context ctx: meta + x H2D, kernels, y D2H (ms, the card's own events)
SCE_API int sce_pf_times(void* h, int ctx, double* h2d, double* kern, double* d2h) {
    Engine* g = (Engine*) h;
    if (!g || ctx < 0 || ctx >= kPfCtx) return 0;
    PfState* p = pf_of(g, ctx);
    if (h2d) *h2d = p->last_h2d;
    if (kern) *kern = p->last_kern;
    if (d2h) *d2h = p->last_d2h;
    return 1;
}

}  // extern "C"

namespace {
PfState* pf_of(Engine* g, int ctx) {
    static std::mutex mu;
    static std::vector<std::pair<Engine*, PfState*>> all;
    std::lock_guard<std::mutex> lk(mu);
    for (auto& e : all) if (e.first == g) return e.second + ctx;
    all.push_back({g, new PfState[kPfCtx]()});
    return all.back().second + ctx;
}
}  // namespace

// ---- dense matrices on the card (P8: the output head).  One EXL3 matrix (mul1, integer K) kept in VRAM; a call
// takes `rows` fp32 input rows and returns each row's argmax over the outputs (and its value), so a verify window
// never ships a full vocabulary row over the link.  Arithmetic = the AMD dense path's:
//   xh = H128(f16(x) * suh) * scale;  z = xh . W_hat (f32);  y = H128(z) * scale * svh;  argmax(y).
namespace {

__global__ void dense_pre_kernel(const float* x, int in, const uint16_t* suh, float* xh) {
    __shared__ float s[128];
    const int i = blockIdx.x * 128 + threadIdx.x, r = blockIdx.y;
    s[threadIdx.x] = half_round(x[(size_t) r * in + i]) * h16(suh[i]);
    had128_shared(s);
    xh[(size_t) r * in + i] = s[threadIdx.x] * kHadScale;
}
__global__ void dense_post_kernel(const float* z, int out, const uint16_t* svh, float* y) {
    __shared__ float s[128];
    const int i = blockIdx.x * 128 + threadIdx.x, r = blockIdx.y;
    s[threadIdx.x] = z[(size_t) r * out + i];
    had128_shared(s);
    y[(size_t) r * out + i] = s[threadIdx.x] * kHadScale * h16(svh[i]);
}
// one block a row: the first index of the largest value (ties: the lowest index, as a sequential scan)
__global__ void argmax_rows_kernel(const float* y, int n, int32_t* arg, float* mx) {
    const float* row = y + (size_t) blockIdx.x * n;
    float best = -INFINITY; int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = row[i]; if (v > best || (v == best && i < bi)) { best = v; bi = i; } }
    __shared__ float sv[256]; __shared__ int si[256];
    sv[threadIdx.x] = best; si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            const float v = sv[threadIdx.x + o]; const int j = si[threadIdx.x + o];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && j < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = j; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { arg[blockIdx.x] = si[0]; mx[blockIdx.x] = sv[0]; }
}
}  // namespace

extern "C" {
// upload a dense matrix to slot id (0..3): trellis words [ki][nj][16*bits], suh [ki*16], svh [nj*16] (host pointers)
SCE_API int sce_dense_put(void* h, int id, int ki, int nj, int bits, const void* trellis, const uint16_t* suh,
                          const uint16_t* svh, int cap_rows) {
    Engine* g = (Engine*) h;
    if (!g || id < 0 || id > 3 || bits < 2 || bits > 8 || ki <= 0 || nj <= 0 || (ki * 16) % 128 || (nj * 16) % 128 ||
        cap_rows < 1 || cap_rows > 16)
        return 0;
    if (!trellis || !suh || !svh || cudaSetDevice(g->dev) != cudaSuccess) return 0;
    // Prepare a replacement without touching the published slot. Every failed allocation,
    // upload or event creation releases the resources acquired by this attempt.
    DenseMat d;
    struct UploadGuard { DenseMat& d; ~UploadGuard() { release_dense(d); } } guard{d};
    const size_t tb = (size_t) ki * nj * 16 * bits * 2, in = (size_t) ki * 16, out = (size_t) nj * 16;
    if (cudaMalloc(&d.trellis, tb) != cudaSuccess || cudaMalloc(&d.suh, in * 2) != cudaSuccess || cudaMalloc(&d.svh, out * 2) != cudaSuccess ||
        cudaMalloc(&d.d_x, cap_rows * in * 4) != cudaSuccess || cudaMalloc(&d.d_xh, cap_rows * in * 4) != cudaSuccess ||
        cudaMalloc(&d.d_z, cap_rows * out * 4) != cudaSuccess || cudaMalloc(&d.d_y, cap_rows * out * 4) != cudaSuccess ||
        cudaMalloc(&d.d_arg, cap_rows * 4) != cudaSuccess || cudaMalloc(&d.d_max, cap_rows * 4) != cudaSuccess ||
        cudaMalloc((void**) &d.d_blobs, cap_rows * sizeof(void*)) != cudaSuccess || cudaMalloc(&d.d_gs, (cap_rows + 2) * 4) != cudaSuccess ||
        cudaMalloc(&d.d_ix, cap_rows * 4) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    if (cudaMemcpy(d.trellis, trellis, tb, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemcpy(d.suh, suh, in * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d.svh, svh, out * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return 0;
    const uint8_t* bl[16];
    int32_t ix[16];
    for (int i = 0; i < cap_rows; ++i) { bl[i] = (const uint8_t*) d.trellis; ix[i] = i; }
    if (cudaMemcpy(d.d_blobs, bl, (size_t) cap_rows * sizeof(void*), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d.d_ix, ix, (size_t) cap_rows * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaStreamCreateWithFlags(&d.st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&d.e0) != cudaSuccess || cudaEventCreate(&d.e1) != cudaSuccess)
        return 0;
    d.ki = ki; d.nj = nj; d.bits = bits; d.cap_rows = cap_rows;
    release_dense(g->dense[id]);
    g->dense[id] = d;
    d = {};
    return 1;
}
// rows x [rows][ki*16] fp32 (host) -> arg[rows], mx[rows] (host); ms = the card's span (copies included)
SCE_API int sce_dense_argmax(void* h, int id, int rows, const float* x, int32_t* arg, float* mx, double* ms) {
    Engine* g = (Engine*) h;
    if (!g || id < 0 || id > 3) return 0;
    DenseMat& d = g->dense[id];
    if (!d.trellis || rows < 1 || rows > d.cap_rows) return 0;
    cudaSetDevice(g->dev);
    const int in = d.ki * 16, out = d.nj * 16;
    cudaEventRecord(d.e0, d.st);
    if (cudaMemcpyAsync(d.d_x, x, (size_t) rows * in * 4, cudaMemcpyHostToDevice, d.st) != cudaSuccess) return 0;
    dense_pre_kernel<<<dim3(in / 128, rows), 128, 0, d.st>>>(d.d_x, in, d.suh, d.d_xh);
    // groups of up to 4 rows sharing the matrix: [0,4), [4,8), ...
    int32_t gs[18]; int ng = 0;
    for (int r = 0; r < rows; r += 4) gs[ng++] = r;
    gs[ng] = rows;
    cudaMemcpyAsync(d.d_gs, gs, (size_t) (ng + 1) * 4, cudaMemcpyHostToDevice, d.st);
    switch (d.bits) {
    case 4: grouped_gemv<4><<<dim3(ng * d.nj, 1), kThreads, 0, d.st>>>(d.d_blobs, 0, 0, d.d_xh, in, 0, d.d_z, out, 0, d.ki, d.nj, d.d_gs, d.d_ix); break;
    case 5: grouped_gemv<5><<<dim3(ng * d.nj, 1), kThreads, 0, d.st>>>(d.d_blobs, 0, 0, d.d_xh, in, 0, d.d_z, out, 0, d.ki, d.nj, d.d_gs, d.d_ix); break;
    case 6: grouped_gemv<6><<<dim3(ng * d.nj, 1), kThreads, 0, d.st>>>(d.d_blobs, 0, 0, d.d_xh, in, 0, d.d_z, out, 0, d.ki, d.nj, d.d_gs, d.d_ix); break;
    default: return 0;
    }
    dense_post_kernel<<<dim3(out / 128, rows), 128, 0, d.st>>>(d.d_z, out, d.svh, d.d_y);
    argmax_rows_kernel<<<rows, 256, 0, d.st>>>(d.d_y, out, d.d_arg, d.d_max);
    cudaMemcpyAsync(arg, d.d_arg, (size_t) rows * 4, cudaMemcpyDeviceToHost, d.st);
    cudaMemcpyAsync(mx, d.d_max, (size_t) rows * 4, cudaMemcpyDeviceToHost, d.st);
    cudaEventRecord(d.e1, d.st);
    if (cudaEventSynchronize(d.e1) != cudaSuccess) return 0;
    if (ms) { float f = 0; cudaEventElapsedTime(&f, d.e0, d.e1); *ms = f; }
    return 1;
}
}  // extern "C"
