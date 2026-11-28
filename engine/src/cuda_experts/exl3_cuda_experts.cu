// src/cuda_experts/exl3_cuda_experts.cu - an NVIDIA expert engine for the EXL3 port, built SEPARATELY with nvcc into
// strata_cuda_experts.dll and loaded at run time by the HIP-built engine (LoadLibrary + the C ABI in
// include/strata/cuda_experts/cuda_experts_abi.h).  The DLL links its own CUDA runtime (static); no HIP or Strata
// header is included, so the two vendor runtimes never meet in one translation unit or symbol table.
//
// What it does: holds canonical EXL3 expert blobs (the same bytes as the AMD cache slots, gate|up|down planes) in its
// VRAM and computes routed-expert rows for them: x rows in, FFN rows out, both through its own pinned host buffers
// (no cross-vendor P2P is assumed).  The arithmetic is the AMD decode path's (src/kernels/cuda/exl3_fused.cu):
//   xh = H128(f16(x) * suh) -> z = xh . W_hat (f32, tile decode in registers) -> H128 * svh;
//   h = f16(silu(g) * u) -> * suh_d -> H128 -> down -> H128 * svh_d
// with the mul1 codebook value computed exactly as the reference (byte sum + 0x6400 as fp16, one fp16 fma).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdlib>
#include <numeric>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#include "../../include/strata/cuda_experts/cuda_experts_abi.h"

namespace {

constexpr int kWaves = 8;
constexpr int kThreads = 256;
constexpr float kHadScale = 0.08838834764831844055f;

__device__ __forceinline__ float h16(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float half_round(float v) { return __half2float(__float2half_rn(v)); }

// two mul1 codebook values: byte sums (+0x6400 = 1024 + s as fp16), the affine map as one packed fp16 fma
__device__ __forceinline__ void dec2(uint32_t wa, uint32_t wb, float& va, float& vb) {
    const uint32_t sa = __vsadu4(wa * 0x83DCD12Du, 0u) + 0x6400u;
    const uint32_t sb = __vsadu4(wb * 0x83DCD12Du, 0u) + 0x6400u;
    const __half2 h = __halves2half2(__ushort_as_half((unsigned short) sa), __ushort_as_half((unsigned short) sb));
    const __half2 r = __hfma2(h, __half2half2(__ushort_as_half((unsigned short) 0x1EEE)),
                              __half2half2(__ushort_as_half((unsigned short) 0xC931)));
    va = __low2float(r);
    vb = __high2float(r);
}

__host__ __device__ constexpr int lane_words(int K) {
    int need = 0;
    for (int L = 0; L < 32; ++L) {
        const int s = (8 * L + 1) * K - 16 + 256 * K;
        const int last = (s & 31) + 7 * K + 16;
        const int w = (last + 31) / 32;
        need = w > need ? w : need;
    }
    return need;
}
__device__ __forceinline__ uint32_t window_at(uint64_t hi, uint64_t lo, int off) {
    uint64_t v;
    if (off < 64) v = off ? ((hi << off) | (lo >> (64 - off))) : hi;
    else v = lo << (off - 64);
    return (uint32_t) (v >> 48);
}

// z[e][role][j] = sum_i xh[e][role][i] * W_hat[i][j]; blockIdx.x = entry * nj + tn, blockIdx.y = role
template <int K>
__global__ void __launch_bounds__(kThreads) gemv_kernel(const uint8_t* const* blobs, uint32_t toff0, uint32_t toff1,
                                                        const float* xh, long xh_e, long xh_role, float* z, long z_e,
                                                        long z_role, int ki, int nj, int S = 1, long z_s = 0) {
    const int e = blockIdx.x / nj, tn = blockIdx.x % nj, role = blockIdx.y, sp = blockIdx.z;
    const uint16_t* trellis = (const uint16_t*) (blobs[e] + (role ? toff1 : toff0));
    const float* x = xh + (size_t) e * xh_e + (size_t) role * xh_role;
    float* zz = z + (size_t) e * z_e + (size_t) role * z_role + (size_t) sp * z_s;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int W16 = 16 * K, NW = 8 * K, RING = 256 * K;
    const int r0 = (lane & 3) * 2, c0 = lane >> 2;
    const int s = (8 * lane + 1) * K - 16 + RING, iF = s >> 5;
    int off[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) off[j] = s + j * K - 32 * iF;
    constexpr int NL = lane_words(K);
    int widx[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) widx[q] = (iF + (q < NL ? q : 0)) % NW;
    float a0 = 0.f, a1 = 0.f;
    for (int tk = wave + kWaves * sp; tk < ki; tk += kWaves * S) {
        const uint32_t* p32 = (const uint32_t*) (trellis + ((size_t) tk * nj + tn) * W16);
        uint32_t wv[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[q] = q < NL ? p32[widx[q]] : 0u;
        const uint64_t hi = ((uint64_t) wv[0] << 32) | wv[1], lo = ((uint64_t) wv[2] << 32) | wv[3];
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; j += 2) dec2(window_at(hi, lo, off[j]), window_at(hi, lo, off[j + 1]), v[j], v[j + 1]);
        const float* xr = x + tk * 16 + r0;
        const float x0 = xr[0], x1 = xr[1], x8 = xr[8], x9 = xr[9];
        a0 += v[0] * x0 + v[1] * x1 + v[2] * x8 + v[3] * x9;
        a1 += v[4] * x0 + v[5] * x1 + v[6] * x8 + v[7] * x9;
    }
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    __shared__ float red[kWaves][16];
    if ((lane & 3) == 0) { red[wave][c0] = a0; red[wave][c0 + 8] = a1; }
    __syncthreads();
    if (threadIdx.x < 16) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < kWaves; ++w) sum += red[w][threadIdx.x];
        zz[tn * 16 + threadIdx.x] = sum;
    }
}


// Four rows sharing one expert: reuse the exact decoded weights, preserve FP32 sum order.
template<int K>
__global__ void __launch_bounds__(kThreads) grouped_gemv(const uint8_t* const* blobs,uint32_t toff0,uint32_t toff1,
 const float* xh,long xh_e,long xh_role,float* z,long z_e,long z_role,int ki,int nj,const int32_t* start,const int32_t* ix) {
    const int g=blockIdx.x/nj,tn=blockIdx.x%nj,role=blockIdx.y;
    const int b=start[g],nr=start[g+1]-b;
    const uint16_t* tr=(const uint16_t*)(blobs[ix[b]]+(role?toff1:toff0));
    const int wave=threadIdx.x>>5,lane=threadIdx.x&31;
    constexpr int W16=16*K,NW=8*K,RING=256*K,NL=lane_words(K);
    const int r0=(lane&3)*2,c0=lane>>2;
    const int si=(8*lane+1)*K-16+RING,iF=si>>5;
    int off[8],widx[4];
    #pragma unroll
    for(int j=0;j<8;++j)off[j]=si+j*K-32*iF;
    #pragma unroll
    for(int q=0;q<4;++q)widx[q]=(iF+(q<NL?q:0))%NW;
    float a0[4]={},a1[4]={};
    // EXL3_CUDA_GEMV_U tiles in flight per wave (P8: the K6 head at U=1 reached ~367 GB/s of the 3080 Ti's 912); the
    // tiles are still accumulated in k order, so the sums do not change.  Measured (cuda_head_bench, cuda_parity):
    // U=4 head 1 row 1.37 vs 1.30 ms, 4 rows 1.63 vs 1.77 ms, expert decode n=1 equal - default stays U=1
#ifndef EXL3_CUDA_GEMV_U
#define EXL3_CUDA_GEMV_U 1
#endif
    constexpr int U=EXL3_CUDA_GEMV_U;
    for(int tk0=wave;tk0<ki;tk0+=kWaves*U){
        uint32_t w[U][4];
        #pragma unroll
        for(int u=0;u<U;++u){
            const int tk=tk0+u*kWaves;
            const uint32_t* p=(const uint32_t*)(tr+((size_t)(tk<ki?tk:0)*nj+tn)*W16);
            #pragma unroll
            for(int q=0;q<4;++q)w[u][q]=(q<NL&&tk<ki)?p[widx[q]]:0u;
        }
        #pragma unroll
        for(int u=0;u<U;++u){
            const int tk=tk0+u*kWaves;
            if(tk>=ki)break;
            uint64_t hi=((uint64_t)w[u][0]<<32)|w[u][1],ll=((uint64_t)w[u][2]<<32)|w[u][3];
            float v[8];
            #pragma unroll
            for(int j=0;j<8;j+=2)dec2(window_at(hi,ll,off[j]),window_at(hi,ll,off[j+1]),v[j],v[j+1]);
            #pragma unroll
            for(int row=0;row<4;++row)if(row<nr){
                const float* xr=xh+(size_t)ix[b+row]*xh_e+(size_t)role*xh_role+tk*16+r0;
                const float x0=xr[0],x1=xr[1],x8=xr[8],x9=xr[9];
                a0[row]+=v[0]*x0+v[1]*x1+v[2]*x8+v[3]*x9;
                a1[row]+=v[4]*x0+v[5]*x1+v[6]*x8+v[7]*x9;
            }
        }
    }
    __shared__ float red[4][kWaves][16];
    #pragma unroll
    for(int row=0;row<4;++row)if(row<nr){
        a0[row]+=__shfl_xor_sync(0xffffffffu,a0[row],1);
        a0[row]+=__shfl_xor_sync(0xffffffffu,a0[row],2);
        a1[row]+=__shfl_xor_sync(0xffffffffu,a1[row],1);
        a1[row]+=__shfl_xor_sync(0xffffffffu,a1[row],2);
        if((lane&3)==0){red[row][wave][c0]=a0[row];red[row][wave][c0+8]=a1[row];}
    }
    __syncthreads();
    if(threadIdx.x<16){
        #pragma unroll
        for(int row=0;row<4;++row)if(row<nr){
            float sum=0.f;
            #pragma unroll
            for(int w=0;w<kWaves;++w)sum+=red[row][w][threadIdx.x];
            z[(size_t)ix[b+row]*z_e+(size_t)role*z_role+tn*16+threadIdx.x]=sum;
        }
    }
}
__device__ __forceinline__ void had128_shared(float* x) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int h = 1; h < 128; h <<= 1) {
        __syncthreads();
        float a = 0.f, b = 0.f;
        int i = 0;
        if (tid < 64) { i = (tid / h) * (2 * h) + (tid % h); a = x[i]; b = x[i + h]; }
        __syncthreads();
        if (tid < 64) { x[i] = a + b; x[i + h] = a - b; }
    }
    __syncthreads();
}

struct Args {
    const uint8_t* const* blobs;   // per entry
    const int32_t* xrow;           // per entry: its input row
    const int32_t* orow;           // per entry: its output row
    const float* x;                // [rows][H]
    float* out;                    // [entries][H] (orow)
    float *xh_gu, *z_gu, *xh_d, *z_d;
    uint32_t su[3], sv[3];
    int H, FF;
    int S = 1; long zgu_s = 0, zd_s = 0;   // K splits of the two GEMVs: partial s of z at + s * stride, summed in order
};

__global__ void prescale_gu_kernel(Args a) {
    const int e = blockIdx.x, blk = blockIdx.y, role = blockIdx.z;
    const uint8_t* b = a.blobs[e];
    const uint16_t* suh = (const uint16_t*) (b + a.su[role]);
    __shared__ float s[128];
    const int i = blk * 128 + threadIdx.x;
    s[threadIdx.x] = half_round(a.x[(size_t) a.xrow[e] * a.H + i]) * h16(suh[i]);
    had128_shared(s);
    a.xh_gu[((size_t) e * 2 + role) * a.H + i] = s[threadIdx.x] * kHadScale;
}
__global__ void mid_kernel(Args a) {
    const int e = blockIdx.x, blk = blockIdx.y;
    const uint8_t* b = a.blobs[e];
    const int i = blk * 128 + threadIdx.x;
    __shared__ float g[128], u[128];
    {
        float gs = 0.f, us = 0.f;
        for (int sp = 0; sp < a.S; ++sp) {
            gs += a.z_gu[((size_t) e * 2 + 0) * a.FF + i + (size_t) sp * a.zgu_s];
            us += a.z_gu[((size_t) e * 2 + 1) * a.FF + i + (size_t) sp * a.zgu_s];
        }
        g[threadIdx.x] = gs; u[threadIdx.x] = us;
    }
    had128_shared(g);
    had128_shared(u);
    const float gv = g[threadIdx.x] * kHadScale * h16(((const uint16_t*) (b + a.sv[0]))[i]);
    const float uv = u[threadIdx.x] * kHadScale * h16(((const uint16_t*) (b + a.sv[1]))[i]);
    const float hv = (gv / (1.0f + expf(-gv))) * uv;
    __syncthreads();
    g[threadIdx.x] = half_round(hv) * h16(((const uint16_t*) (b + a.su[2]))[i]);
    had128_shared(g);
    a.xh_d[(size_t) e * a.FF + i] = g[threadIdx.x] * kHadScale;
}
__global__ void post_kernel(Args a) {
    const int e = blockIdx.x, blk = blockIdx.y;
    const uint8_t* b = a.blobs[e];
    const int i = blk * 128 + threadIdx.x;
    __shared__ float s[128];
    {
        float zs = 0.f;
        for (int sp = 0; sp < a.S; ++sp) zs += a.z_d[(size_t) e * a.H + i + (size_t) sp * a.zd_s];
        s[threadIdx.x] = zs;
    }
    had128_shared(s);
    a.out[(size_t) a.orow[e] * a.H + i] = s[threadIdx.x] * kHadScale * h16(((const uint16_t*) (b + a.sv[2]))[i]);
}

struct DenseMat {
    uint16_t* trellis = nullptr; uint16_t* suh = nullptr; uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0;
    float *d_x = nullptr, *d_xh = nullptr, *d_z = nullptr, *d_y = nullptr;
    int32_t* d_arg = nullptr; float* d_max = nullptr;
    int cap_rows = 0;
    const uint8_t** d_blobs = nullptr; int32_t* d_gs = nullptr; int32_t* d_ix = nullptr;
    cudaStream_t st = nullptr; cudaEvent_t e0 = nullptr, e1 = nullptr;
};

void release_dense(DenseMat& d) {
    if (d.st) (void)cudaStreamSynchronize(d.st);
    if (d.trellis) (void)cudaFree(d.trellis);
    if (d.suh) (void)cudaFree(d.suh);
    if (d.svh) (void)cudaFree(d.svh);
    if (d.d_x) (void)cudaFree(d.d_x);
    if (d.d_xh) (void)cudaFree(d.d_xh);
    if (d.d_z) (void)cudaFree(d.d_z);
    if (d.d_y) (void)cudaFree(d.d_y);
    if (d.d_arg) (void)cudaFree(d.d_arg);
    if (d.d_max) (void)cudaFree(d.d_max);
    if (d.d_blobs) (void)cudaFree(d.d_blobs);
    if (d.d_gs) (void)cudaFree(d.d_gs);
    if (d.d_ix) (void)cudaFree(d.d_ix);
    if (d.e0) (void)cudaEventDestroy(d.e0);
    if (d.e1) (void)cudaEventDestroy(d.e1);
    if (d.st) (void)cudaStreamDestroy(d.st);
    d = {};
}

struct Engine {
    DenseMat dense[4];
    int dev = -1;
    SceDesc d{};
    int slots = 0, max_entries = 0, max_rows = 0;
    uint64_t stride = 0;
    uint8_t* cache = nullptr;      // slots * stride
    // one pinned host block: [meta (entries*3 ints + entries ptrs)][x rows][out rows]
    uint8_t* h_blk = nullptr;
    uint8_t* d_blk = nullptr;
    uint8_t* hd_blk = nullptr;     // h_blk as the device sees it (mapped): the zero-copy decode path reads / writes there
    size_t meta_bytes = 0, x_bytes = 0, out_bytes = 0;
    float* d_scratch = nullptr;
    cudaStream_t st = nullptr;
    cudaEvent_t done = nullptr;
    int pending_entries = 0; // one in-flight launch per handle; wait before touching buffers
    struct Replay { int n,rows,groups; cudaGraphExec_t exec; };
    std::vector<Replay> replay;
    bool graph_disabled=false;
    uint64_t graph_hits=0,graph_misses=0;
};

void seterr(char* err, int n, const char* what, cudaError_t e) {
    if (err && n > 0) std::snprintf(err, (size_t) n, "%s: %s", what, cudaGetErrorString(e));
}

}  // namespace

extern "C" {

SCE_API int sce_abi_version() { return SCE_ABI_VERSION; }

SCE_API int sce_device_count() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

SCE_API int sce_device_info(int dev, char* name, int name_len, uint64_t* free_bytes, uint64_t* total_bytes) {
    cudaError_t rc=cudaSetDevice(dev);
    if(rc!=cudaSuccess){std::fprintf(stderr,"sce_device_info: cudaSetDevice(%d): %s (%d)\n",dev,cudaGetErrorString(rc),(int)rc);return 0;}
    cudaDeviceProp p{};
    rc=cudaGetDeviceProperties(&p,dev);
    if(rc!=cudaSuccess){std::fprintf(stderr,"sce_device_info: cudaGetDeviceProperties: %s (%d)\n",cudaGetErrorString(rc),(int)rc);return 0;}
    if (name && name_len > 0) std::snprintf(name, (size_t) name_len, "%s (sm_%d%d, PCI %02x:%02x)", p.name, p.major, p.minor,
                                            p.pciBusID, p.pciDeviceID);
    size_t f = 0, t = 0;
    rc=cudaMemGetInfo(&f,&t);
    if(rc!=cudaSuccess){std::fprintf(stderr,"sce_device_info: cudaMemGetInfo: %s (%d)\n",cudaGetErrorString(rc),(int)rc);return 0;}
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return 1;
}

// PCIe probe: pinned H2D / D2H bandwidth (MB/s) for `bytes`, and the round-trip latency of a 10 KB copy pair (us)
SCE_API int sce_probe(int dev, uint64_t bytes, double* h2d_gbs, double* d2h_gbs, double* rt_us) {
    if (bytes < 10240 || bytes > (64ull << 20) || cudaSetDevice(dev) != cudaSuccess) return 0;
    void *h = nullptr, *dv = nullptr;
    if (cudaHostAlloc(&h, bytes, cudaHostAllocDefault) != cudaSuccess) return 0;
    if (cudaMalloc(&dv, bytes) != cudaSuccess) { cudaFreeHost(h); return 0; }
    std::memset(h, 1, bytes);
    cudaStream_t s;
    if (cudaStreamCreate(&s) != cudaSuccess) { cudaFree(dv); cudaFreeHost(h); return 0; }
    auto time_copy = [&](cudaMemcpyKind k, size_t n, int reps) {
        cudaMemcpyAsync(k == cudaMemcpyHostToDevice ? dv : h, k == cudaMemcpyHostToDevice ? h : dv, n, k, s);
        cudaStreamSynchronize(s);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i)
            cudaMemcpyAsync(k == cudaMemcpyHostToDevice ? dv : h, k == cudaMemcpyHostToDevice ? h : dv, n, k, s);
        cudaStreamSynchronize(s);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    const double th = time_copy(cudaMemcpyHostToDevice, bytes, 5), td = time_copy(cudaMemcpyDeviceToHost, bytes, 5);
    if (h2d_gbs) *h2d_gbs = bytes / th / 1e9;
    if (d2h_gbs) *d2h_gbs = bytes / td / 1e9;
    // a decode-sized round trip: 10 KB in, 10 KB out, synchronised
    cudaMemcpyAsync(dv, h, 10240, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(h, dv, 10240, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) {
        cudaMemcpyAsync(dv, h, 10240, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(h, dv, 10240, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
    }
    if (rt_us) *rt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
    cudaStreamDestroy(s);
    cudaFree(dv);
    cudaFreeHost(h);
    return 1;
}

SCE_API void* sce_open(int dev, const SceDesc* desc, int slots, int max_entries, int max_rows, char* err, int err_len) {
    if (!desc || slots <= 0 || slots > 24576 || max_entries <= 0 || max_entries > 65536 ||
        max_rows <= 0 || max_rows > 65536 || desc->H <= 0 || desc->FF <= 0 ||
        desc->H > 16384 || desc->FF > 16384 || desc->blob_bytes == 0 ||
        desc->blob_bytes > (1ull << 30)) return nullptr;
    // Every plane must lie entirely inside the canonical blob; no unchecked device dereferences.
    for (int r = 0; r < 3; ++r) {
        const uint64_t in = r == 2 ? desc->FF : desc->H, out = r == 2 ? desc->H : desc->FF;
        const uint64_t sizes[] = {in * out / 2, in * 2, out * 2};
        const uint64_t offs[] = {desc->tr[r], desc->su[r], desc->sv[r]};
        for (int p = 0; p < 3; ++p)
            if (offs[p] % (p == 0 ? 4 : 2) || offs[p] > desc->blob_bytes || sizes[p] > desc->blob_bytes - offs[p]) return nullptr;
    }
    if (desc->bits[0] != 4 || desc->bits[1] != 4 || desc->bits[2] != 4 || desc->cb != 2 || desc->H % 128 || desc->FF % 128) {
        if (err) std::snprintf(err, (size_t) err_len, "sce: only K4 mul1 experts with 128-multiple widths");
        return nullptr;
    }
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) { seterr(err, err_len, "sce: cudaSetDevice", e); return nullptr; }
    Engine* g = new Engine();
    g->dev = dev; g->d = *desc; g->slots = slots; g->max_entries = max_entries; g->max_rows = max_rows;
    g->stride = (desc->blob_bytes + 255) & ~255ull;
    const int H = desc->H, FF = desc->FF;
    g->meta_bytes = ((size_t) max_entries * (4 * sizeof(int32_t) + sizeof(void*)) + 512) & ~(size_t) 255;
    g->x_bytes = (size_t) max_rows * H * sizeof(float);
    g->out_bytes = (size_t) max_entries * H * sizeof(float);
    const size_t blk = g->meta_bytes + g->x_bytes + g->out_bytes;
    const size_t scratch = (size_t) max_entries * (2 * H + 2 * FF + FF + H) * sizeof(float);
    if ((e = cudaMalloc(&g->cache, (size_t) slots * g->stride)) != cudaSuccess ||
        (e = cudaMalloc(&g->d_blk, blk)) != cudaSuccess || (e = cudaMalloc(&g->d_scratch, scratch)) != cudaSuccess ||
        (e = cudaHostAlloc(&g->h_blk, blk, cudaHostAllocMapped | cudaHostAllocPortable)) != cudaSuccess ||
        (e = cudaHostGetDevicePointer((void**) &g->hd_blk, g->h_blk, 0)) != cudaSuccess ||
        (e = cudaStreamCreateWithFlags(&g->st, cudaStreamNonBlocking)) != cudaSuccess ||
        (e = cudaEventCreateWithFlags(&g->done, cudaEventDisableTiming)) != cudaSuccess) {
        seterr(err, err_len, "sce: allocation", e);
        cudaGetLastError();
        if (g->cache) cudaFree(g->cache);
        if (g->d_blk) cudaFree(g->d_blk);
        if (g->d_scratch) cudaFree(g->d_scratch);
        if (g->h_blk) cudaFreeHost(g->h_blk);
        if (g->st) cudaStreamDestroy(g->st);
        if (g->done) cudaEventDestroy(g->done);
        delete g;
        return nullptr;
    }
    return g;
}

SCE_API void sce_close(void* h) {
    Engine* g = (Engine*) h;
    if (!g) return;
    cudaSetDevice(g->dev);
    if(g->st)cudaStreamSynchronize(g->st);
    for(auto& r:g->replay)cudaGraphExecDestroy(r.exec);
    if(g->graph_hits||g->graph_misses)std::fprintf(stderr,"sce graphs: %llu replays %llu captures\n",(unsigned long long)g->graph_hits,(unsigned long long)g->graph_misses);
    cudaStreamSynchronize(g->st);
    cudaFree(g->cache); cudaFree(g->d_blk); cudaFree(g->d_scratch); cudaFreeHost(g->h_blk);
    cudaStreamDestroy(g->st); cudaEventDestroy(g->done);
    for (auto& d : g->dense) release_dense(d);
    delete g;
}

SCE_API int sce_put(void* h, int slot, const void* blob) {
    Engine* g = (Engine*) h;
    if (!g || !blob || g->pending_entries || slot < 0 || slot >= g->slots || cudaSetDevice(g->dev) != cudaSuccess) return 0;
    return cudaMemcpy(g->cache + (size_t) slot * g->stride, blob, g->d.blob_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

// Storage-tier baseline: exact canonical bytes, no requantization.
SCE_API int sce_get(void* h, int slot, void* blob) {
    Engine* g = (Engine*) h;
    if (!g || !blob || g->pending_entries || slot < 0 || slot >= g->slots || cudaSetDevice(g->dev) != cudaSuccess) return 0;
    return cudaMemcpy(blob, g->cache + (size_t) slot * g->stride, g->d.blob_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}

SCE_API float* sce_x_rows(void* h) { Engine* g = (Engine*) h; return g ? (float*) (g->h_blk + g->meta_bytes) : nullptr; }
SCE_API float* sce_out_rows(void* h) {
    Engine* g = (Engine*) h;
    return g ? (float*) (g->h_blk + g->meta_bytes + g->x_bytes) : nullptr;
}

// entries [0, n): expert in `slot[i]`, input row xrow[i] of sce_x_rows (rows [0, n_rows) are copied up), output row i
// of sce_out_rows.  Asynchronous: sce_wait() returns when the rows are in sce_out_rows.
SCE_API int sce_launch(void* h, int n, const int32_t* slot, const int32_t* xrow, int n_rows) {
    Engine* g = (Engine*) h;
    if (!g || !slot || !xrow || g->pending_entries || n <= 0 || n > g->max_entries || n_rows <= 0 || n_rows > g->max_rows || cudaSetDevice(g->dev) != cudaSuccess) return 0;
    int32_t* m_x = (int32_t*) g->h_blk;
    int32_t* m_o = m_x + g->max_entries;
    const uint8_t** m_p = (const uint8_t**) (((uintptr_t) (m_o + g->max_entries) + 15) & ~(uintptr_t) 15);
    const size_t poff = (size_t) ((uint8_t*) m_p - g->h_blk);
    for (int i = 0; i < n; ++i) {
        if (slot[i] < 0 || slot[i] >= g->slots || xrow[i] < 0 || xrow[i] >= n_rows) return 0;
        m_x[i] = xrow[i];
        m_o[i] = i;
        m_p[i] = g->cache + (size_t) slot[i] * g->stride;
    }
    const int H = g->d.H, FF = g->d.FF;
    int32_t* gs=(int32_t*)(m_p+g->max_entries);
    int32_t* gi=gs+g->max_entries+1;
    const size_t goff=(uint8_t*)gs-g->h_blk, ioff=(uint8_t*)gi-g->h_blk;
    int groups=0;
    const char* mode=std::getenv("STRATA_EXL3_CUDA_GROUP4");
    bool batched=mode&&mode[0]=='1'&&n>=4;
    if(batched){
        std::iota(gi,gi+n,0);
        std::sort(gi,gi+n,[&](int a,int b){return slot[a]<slot[b];});
        gs[0]=0;
        for(int i=1;i<n;++i)if(slot[gi[i]]!=slot[gi[i-1]]||i-gs[groups]==4)gs[++groups]=i;
        gs[++groups]=n;
        batched=n>=2*groups;
    }
    // Capture the entire fixed-shape FFN graph, including pinned staging copies.
    // Pointer table and activation contents may change on every replay.
    // STRATA_EXL3_CUDA_ZC (default on): the kernels read meta / x and write the rows straight in the mapped pinned block
    // (no H2D / D2H nodes); STRATA_EXL3_CUDA_SPLITK=S (default 4) splits both GEMVs' k loop over S block planes for a
    // window of <= 8 entries (more blocks for the few experts a decode miss window has), the partials summed in order
    static const bool zc = [] { const char* v = std::getenv("STRATA_EXL3_CUDA_ZC"); return !(v && v[0] == '0'); }();
    static const int splitk = [] { const char* v = std::getenv("STRATA_EXL3_CUDA_SPLITK"); return v ? std::max(1, std::min(8, std::atoi(v))) : 4; }();
    const int S = (!batched && n <= 8 && n * splitk <= g->max_entries) ? splitk : 1;
    auto enqueue = [&]() -> bool {
    const bool zc_now = zc && n <= 16;   // (more entries: the copies win, measured n=32/64)
    uint8_t* blk = zc_now ? g->hd_blk : g->d_blk;
    // one upload: the meta block and the x rows (they are adjacent)
    if (!zc_now && cudaMemcpyAsync(g->d_blk, g->h_blk, g->meta_bytes+(size_t)n_rows*H*sizeof(float),cudaMemcpyHostToDevice,g->st)!=cudaSuccess) {
        return false;
    }
    Args a{};
    a.xrow = (const int32_t*) blk;
    a.orow = (const int32_t*) blk + g->max_entries;
    a.blobs = (const uint8_t* const*) (blk + poff);
    a.x = (const float*) (blk + g->meta_bytes);
    a.out = (float*) (blk + g->meta_bytes + g->x_bytes);
    a.S = S; a.zgu_s = (long) n * 2 * FF; a.zd_s = (long) n * H;
    float* f = g->d_scratch;
    a.xh_gu = f; f += (size_t) n * 2 * H;
    a.z_gu = f; f += (size_t) n * 2 * FF * S;
    a.xh_d = f; f += (size_t) n * FF;
    a.z_d = f;
    for (int r = 0; r < 3; ++r) { a.su[r] = g->d.su[r]; a.sv[r] = g->d.sv[r]; }
    a.H = H; a.FF = FF;
    prescale_gu_kernel<<<dim3(n, H / 128, 2), 128, 0, g->st>>>(a);
    if(batched)grouped_gemv<4><<<dim3(groups*(FF/16),2),kThreads,0,g->st>>>(a.blobs,g->d.tr[0],g->d.tr[1],a.xh_gu,2L*H,H,a.z_gu,2L*FF,FF,H/16,FF/16,(int32_t*)(blk+goff),(int32_t*)(blk+ioff));
    else gemv_kernel<4><<<dim3(n * (FF / 16), 2, S), kThreads, 0, g->st>>>(a.blobs, g->d.tr[0], g->d.tr[1], a.xh_gu, 2L * H, H, a.z_gu,
                                                                  2L * FF, FF, H / 16, FF / 16, S, a.zgu_s);
    mid_kernel<<<dim3(n, FF / 128), 128, 0, g->st>>>(a);
    if(batched)grouped_gemv<4><<<dim3(groups*(H/16),1),kThreads,0,g->st>>>(a.blobs,g->d.tr[2],0,a.xh_d,FF,0,a.z_d,H,0,FF/16,H/16,(int32_t*)(blk+goff),(int32_t*)(blk+ioff));
    else gemv_kernel<4><<<dim3(n * (H / 16), 1, S), kThreads, 0, g->st>>>(a.blobs, g->d.tr[2], 0, a.xh_d, FF, 0, a.z_d, H, 0, FF / 16,
                                                                 H / 16, S, a.zd_s);
    post_kernel<<<dim3(n, H / 128), 128, 0, g->st>>>(a);
    if (!zc_now && cudaMemcpyAsync(g->h_blk + g->meta_bytes + g->x_bytes, g->d_blk + g->meta_bytes + g->x_bytes,
                        (size_t) n * H * sizeof(float), cudaMemcpyDeviceToHost, g->st) != cudaSuccess) {
        return false;
    }
        return cudaPeekAtLastError()==cudaSuccess;
    };
    const char* graph_env=std::getenv("STRATA_EXL3_CUDA_GRAPH");
    const int shape_groups=batched?groups:0;
    bool launched=false;
    if(graph_env&&graph_env[0]=='1'&&!g->graph_disabled&&n<=64&&n_rows<=32){
        auto it=std::find_if(g->replay.begin(),g->replay.end(),[&](const Engine::Replay& r){
            return r.n==n&&r.rows==n_rows&&r.groups==shape_groups+1000*S;});
        if(it!=g->replay.end()){
            if(cudaGraphLaunch(it->exec,g->st)!=cudaSuccess)return 0;
            ++g->graph_hits;launched=true;
        }else if(g->replay.size()<64){
            cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
            if(cudaStreamBeginCapture(g->st,cudaStreamCaptureModeThreadLocal)==cudaSuccess){
                const bool ok=enqueue();
                const auto rc=cudaStreamEndCapture(g->st,&graph);
                if(ok&&rc==cudaSuccess&&graph&&cudaGraphInstantiate(&exec,graph,0)==cudaSuccess){
                    g->replay.push_back({n,n_rows,shape_groups+1000*S,exec});
                    ++g->graph_misses;
                }else{
                    if(exec)cudaGraphExecDestroy(exec);
                    exec=nullptr;g->graph_disabled=true;
                    cudaGetLastError();
                }
                if(graph)cudaGraphDestroy(graph);
                if(exec){
                    if(cudaGraphLaunch(exec,g->st)!=cudaSuccess)return 0;
                    launched=true;
                }
            }else{g->graph_disabled=true;cudaGetLastError();}
        }
    }
    if(!launched&&!enqueue()){cudaStreamSynchronize(g->st);return 0;}
    if (cudaPeekAtLastError() != cudaSuccess || cudaEventRecord(g->done, g->st) != cudaSuccess) {
        cudaStreamSynchronize(g->st);
        return 0;
    }
    g->pending_entries = n;
    return 1;
}

SCE_API int sce_wait(void* h) {
    Engine* g = (Engine*) h;
    if (!g || !g->pending_entries || cudaSetDevice(g->dev) != cudaSuccess) return 0;
    const bool ok = cudaEventSynchronize(g->done) == cudaSuccess;
    if (!ok) cudaStreamSynchronize(g->st);
    g->pending_entries = 0;
    return ok;
}
SCE_API int sce_poll(void* h) {
    Engine* g = (Engine*) h;
    return g && g->pending_entries && cudaSetDevice(g->dev) == cudaSuccess && cudaEventQuery(g->done) == cudaSuccess;
}

}  // extern "C"

#include "exl3_cuda_prefill.inc"
