// tests/exl3_gpu_parity.cu - P2 GPU: a self-contained EXL3 GEMV HIP kernel (decode + Hadamard + matmul)
// checked against the verified CPU codec on REAL experts, gfx1201.  This is the correctness path the
// guide allows before RDNA4 WMMA optimization ("Erst parity, dann Fusionsflags", EXL3-PORT-GUIDE.md
// §2.D/§4 P2).  The decode math mirrors src/kernels/cpu/exl3.cpp bit-for-bit (funnel-shift window,
// procedural codebook, tensor-core un-permute, normalized 128-block Hadamard).  Build with
// -ffp-contract=off so f32 roundings match the CPU reference.
//
// Build: tools/build_exl3_gpu_parity.cmd.  Run: exl3_gpu_parity.exe <model-dir> [device]
#include "strata/artifact/exl3_model.hpp"
#include "strata/kernels/cpu/exl3.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels::cpu;

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    std::printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); std::exit(1); } } while (0)

namespace {

__device__ __host__ float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, exp = (h >> 10) & 0x1F, man = h & 0x3FF, f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else { exp = 127 - 15 + 1; while (!(man & 0x400)) { man <<= 1; --exp; } man &= 0x3FF;
               f = sign | (exp << 23) | (man << 13); }
    } else if (exp == 0x1F) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float out; memcpy(&out, &f, 4); return out;
}
__device__ __host__ uint16_t f2h(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u, absu = u & 0x7FFFFFFFu;
    if (absu >= 0x7F800000u) return (uint16_t)(sign | (absu > 0x7F800000u ? 0x7E00u : 0x7C00u));
    int e = (int)((u >> 23) & 0xFF) - 127 + 15; uint32_t m = u & 0x7FFFFFu;
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u; uint32_t shift = 14 - (uint32_t)e, h = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h; return (uint16_t)(sign | h);
    }
    uint32_t h = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h; return (uint16_t)(sign | h);
}
__device__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c, uint32_t imm) {
    uint32_t r = 0;
    for (int i = 0; i < 8; ++i) {
        uint32_t t = ((imm >> i) & 1) ? ~0u : 0u;
        r |= t & ((i & 4) ? a : ~a) & ((i & 2) ? b : ~b) & ((i & 1) ? c : ~c);
    }
    return r;
}
__device__ uint16_t decode_window(int cb, uint16_t w) {
    uint32_t x = w;
    if (cb == 2) {
        x *= 0x83DCD12Du;
        uint32_t s = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF) + 0x6400u;
        return f2h(fmaf(h2f((uint16_t)(s & 0xFFFF)), h2f(0x1EEEu), h2f(0xC931u)));
    }
    if (cb == 1) x *= 0xCBAC1FEDu; else x = x * 89226354u + 64248484u;
    x = lop3(x, 0x8FFF8FFFu, 0x3B603B60u, 0x6Au);
    return f2h(h2f((uint16_t)(x & 0xFFFF)) + h2f((uint16_t)(x >> 16)));
}
__device__ int window_end(int v, int bits, int frac) {
    if (frac == 0) return (v + 1) * bits;
    const int m = v & 15; return (v >> 4) * (16 * bits + 8) + bits * (m + 1) + ((m + 1) >> 1);
}
__device__ uint16_t window16(const uint16_t* words, int nwords, int bits, int frac, int v) {
    const uint32_t* p32 = (const uint32_t*)words;
    const int nw = nwords / 2, b0 = window_end(v, bits, frac) - 16 + nwords * 16, b2 = b0 + 16;
    const int i0r = b0 >> 5, i1r = (b2 - 1) >> 5, s1 = (i1r + 1) * 32 - b2;
    const uint64_t m = ((uint64_t)p32[i0r % nw] << 32) | (uint64_t)p32[i1r % nw];
    return (uint16_t)((m >> s1) & 0xFFFF);
}
__device__ int perm_idx(int j) {   // tc[j] == row_major[perm[j]]
    const int t = j / 8, jj = j % 8;
    const int r0 = (t % 4) * 2, c0 = t / 4;
    const int r = r0 + ((jj % 4) == 0 ? 0 : (jj % 4) == 1 ? 1 : (jj % 4) == 2 ? 8 : 9);
    const int c = c0 + (jj / 4) * 8;
    return r * 16 + c;
}

// one block per 16x16 tile, 256 threads: decode W_hat tile into row-major fp16.
__global__ void decode_kernel(const uint16_t* trellis, int ki, int nj, int bits, int frac, int cb,
                              uint16_t* what) {
    const int tile = blockIdx.x, tk = tile / nj, tn = tile % nj;
    const int words = 16 * bits + 8 * frac, j = threadIdx.x;
    const uint16_t* tw = trellis + (size_t)tile * words;
    const uint16_t v = decode_window(cb, window16(tw, words, bits, frac, j));
    const int p = perm_idx(j), r = p / 16, c = p % 16, n = nj * 16;
    what[(size_t)(tk * 16 + r) * n + tn * 16 + c] = v;
}

// normalized 128-block Hadamard butterfly on v[n] (n % 128 == 0), in place, f32.
__global__ void had_kernel(float* v, int n) {
    const int base = blockIdx.x * 128;
    __shared__ float x[128];
    const int t = threadIdx.x;
    if (t < 128) x[t] = v[base + t];
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1) {
        if (t < 64) {                       // 64 disjoint pairs per stage
            const int i = (t / h) * (2 * h) + (t % h);
            const float a = x[i], b = x[i + h];
            x[i] = a + b; x[i + h] = a - b;
        }
        __syncthreads();
    }
    if (t < 128) v[base + t] = x[t] * 0.08838834764831844055f;
}

// y[j] = sum_i xh[i] * W_hat[i][j], one thread per output column j (sequential i, matches CPU order).
__global__ void gemv_kernel(const uint16_t* what, const float* xh, int k, int n, float* y) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float acc = 0;
    for (int i = 0; i < k; ++i) acc += xh[i] * h2f(what[(size_t)i * n + j]);
    y[j] = acc;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: exl3_gpu_parity <model-dir> [device]\n"); return 2; }
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    CK(hipSetDevice(dev));
    hipDeviceProp_t prop; CK(hipGetDeviceProperties(&prop, dev));
    std::printf("GPU %d: %s (%s)\n", dev, prop.name, prop.gcnArchName);

    strata::Exl3Model model(argv[1]);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int layers[] = {0, 1, 11, 23, 35, 47};
    const int experts[] = {0, 7, 255, 511};
    int fail = 0, n = 0; double worst = 0;
    for (int l : layers) for (int e : experts) {
        const std::string base = "model.language_model.layers." + std::to_string(l) +
                                 ".mlp.experts." + std::to_string(e) + ".gate_proj";
        strata::Exl3Linear L = model.linear(base);
        const int k = L.in(), nn = L.out();
        // random fp16 activation
        std::vector<uint16_t> x(k);
        std::vector<float> xf(k);
        for (int i = 0; i < k; ++i) { x[i] = f2h(dist(rng)); xf[i] = h2f(x[i]); }

        // CPU reference: folded GEMV
        std::vector<float> ycpu(nn);
        exl3_folded_gemv(L.trellis, L.ki, L.nj, L.bits, (Exl3Codebook)L.cb, L.suh, L.svh,
                         x.data(), 1, ycpu.data(), L.frac);

        // GPU: decode W_hat, xh = H(x*suh), ymid = xh@W_hat, y = H(ymid)*svh
        uint16_t *d_tr, *d_suh, *d_svh, *d_what, *d_x;
        float *d_xh, *d_y;
        CK(hipMalloc(&d_tr, (size_t)L.ki * L.nj * L.words() * 2));
        CK(hipMalloc(&d_suh, (size_t)k * 2)); CK(hipMalloc(&d_svh, (size_t)nn * 2));
        CK(hipMalloc(&d_what, (size_t)k * nn * 2));
        CK(hipMalloc(&d_x, (size_t)k * 2));
        CK(hipMalloc(&d_xh, (size_t)k * 4)); CK(hipMalloc(&d_y, (size_t)nn * 4));
        CK(hipMemcpy(d_tr, L.trellis, (size_t)L.ki * L.nj * L.words() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_suh, L.suh, (size_t)k * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_svh, L.svh, (size_t)nn * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_x, x.data(), (size_t)k * 2, hipMemcpyHostToDevice));

        decode_kernel<<<L.ki * L.nj, 256>>>(d_tr, L.ki, L.nj, L.bits, L.frac, L.cb, d_what);
        // xh[i] = x[i]*suh[i] then Hadamard over k
        {
            // pre-scale on host into a temp then upload (simple, correct)
            std::vector<float> xs(k);
            for (int i = 0; i < k; ++i) xs[i] = xf[i] * h2f(L.suh[i]);
            CK(hipMemcpy(d_xh, xs.data(), (size_t)k * 4, hipMemcpyHostToDevice));
            had_kernel<<<k / 128, 128>>>(d_xh, k);
        }
        gemv_kernel<<<(nn + 127) / 128, 128>>>(d_what, d_xh, k, nn, d_y);
        had_kernel<<<nn / 128, 128>>>(d_y, nn);
        // post-scale by svh on host after readback
        std::vector<float> ygpu(nn);
        CK(hipMemcpy(ygpu.data(), d_y, (size_t)nn * 4, hipMemcpyDeviceToHost));
        for (int j = 0; j < nn; ++j) ygpu[j] *= h2f(L.svh[j]);
        CK(hipDeviceSynchronize());

        double num = 0, den = 0;
        for (int j = 0; j < nn; ++j) {
            double d = (double)ygpu[j] - ycpu[j]; num += d * d; den += (double)ycpu[j] * ycpu[j];
        }
        double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        if (rel > worst) worst = rel;
        if (rel > 2e-3) { std::printf("FAIL L%d E%d rel=%.3e\n", l, e, rel); fail = 1; }
        ++n;
        (void)hipFree(d_tr); (void)hipFree(d_suh); (void)hipFree(d_svh); (void)hipFree(d_what);
        (void)hipFree(d_x); (void)hipFree(d_xh); (void)hipFree(d_y);
    }
    std::printf("GPU EXL3 GEMV probes=%d worst rel=%.3e (GPU vs CPU folded codec)\n", n, worst);
    std::printf("P2 GPU EXL3 GEMV parity: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}