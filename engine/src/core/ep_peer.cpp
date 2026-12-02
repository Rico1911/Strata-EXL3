// src/core/ep_peer.cpp - see include/strata/core/ep_peer.hpp.
#include "strata/core/ep_peer.hpp"

#include <cuda_runtime.h>   // (the HIP build maps these names through the compat layer)

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/kernels/ep_kernels.hpp"
#include "strata/kernels/exl3.hpp"

namespace strata::core {
namespace {
uint64_t al(uint64_t b) { return (b + 255) / 256 * 256; }
}  // namespace

EpRegion ep_region(int64_t n_layers, int64_t max_t, int64_t k, int64_t n_embd) {
    EpRegion r;
    r.rings = (int) (n_layers * 2 + 2);
    r.xq_off = al((uint64_t) max_t * k * 4);
    r.slot_bytes = r.xq_off + al((uint64_t) max_t * n_embd * 4);   // EXL3: the f32 rows the experts read
    uint64_t o = 0;
    r.inbox = o; o += al(2 * r.slot_bytes);
    r.inflag = o; o += al((uint64_t) r.rings * 64);
    r.rows = o; o += al((uint64_t) max_t * k * n_embd * 4);
    r.ret = o; o += al((uint64_t) r.rings * 64);
    r.total = o;
    return r;
}

EpPfLayout ep_pf_layout(uint64_t base, int64_t max_tokens, int64_t max_rows, int64_t n_embd, int64_t n_expert) {
    EpPfLayout p;
    uint64_t o = (base + 4095) / 4096 * 4096;
    p.hdr = o; o += al(sizeof(EpPfHdr));
    p.exps = o; o += al((uint64_t) n_expert * 4);
    p.offs = o; o += al((uint64_t) n_expert * 4);
    p.cnts = o; o += al((uint64_t) n_expert * 4);
    p.rt = o; o += al((uint64_t) max_rows * 4);
    p.x = o; o += al((uint64_t) max_tokens * n_embd * 2);
    p.y = o; o += al((uint64_t) max_rows * n_embd * 4);
    p.total = o;
    return p;
}

EpPeer::~EpPeer() {
    flush_on_.store(false);
    flush_stop_.store(true);
    if (flush_th_.joinable()) flush_th_.join();
}

bool EpPeer::init(uint8_t* dev, uint8_t* host, int64_t n_layers, int64_t n_expert, int64_t k, int64_t n_embd, int64_t max_t,
                  const std::vector<int32_t>& res2_host, const uint8_t* cache_base, const unsigned long long* slot_off_dev,
                  int64_t blob, const Exl3ExpertDesc& desc, std::string& err, int64_t region_layers) {
    dev_ = dev; host_ = host; L_ = n_layers; NE_ = n_expert; K_ = k; N_ = n_embd; MT_ = max_t;
    desc_ = desc; cache_base_ = cache_base; slot_off_ = slot_off_dev; blob_ = blob;
    rg_ = ep_region(region_layers > 0 ? region_layers : n_layers, max_t, k, n_embd);
    if (const char* v = std::getenv("STRATA_EP_SPIN_MAX")) spin_ = (uint32_t) std::strtoul(v, nullptr, 10);
    const size_t nt = (size_t) (L_ * NE_);
    if (res2_host.size() != nt) { err = "ep peer: residency table size"; return false; }
    std::vector<int32_t> absent(nt, -1), notmine(nt, 0);
    for (size_t i = 0; i < nt; ++i) notmine[i] = res2_host[i] >= 0 ? -1 : 0;
    const int64_t capx = MT_ * K_;
    const int64_t i32 = 4 + (capx + 1) + capx + capx;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    const int64_t dst2_off = (ptr_off + 4 * capx + (capx + 1) + 2) & ~1ll;
    plan_i32_ = dst2_off + 4096;   // (the verifier's layout plus generous staging room)
    cudaStream_t s = nullptr;
    bool ok = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
    stream_ = s;
    auto up = [&](int32_t** d, const std::vector<int32_t>& h) {
        ok = ok && cudaMalloc((void**) d, nt * 4) == cudaSuccess && cudaMemcpy(*d, h.data(), nt * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    up(&res2_, res2_host); up(&absent_, absent); up(&notmine_, notmine);
    ok = ok && cudaMalloc((void**) &plan_, (size_t) 2 * (plan_i32_ + 16) * 4) == cudaSuccess &&
         cudaMalloc((void**) &in_, 2 * rg_.slot_bytes) == cudaSuccess &&
         cudaMalloc((void**) &rows_, (size_t) capx * N_ * 4) == cudaSuccess &&
         cudaMalloc(&scratch_, (size_t) strata::kernels::exl3_moe_grouped_scratch_bytes(desc_, (int) capx)) == cudaSuccess &&
         cudaMalloc((void**) &ctr_, 64) == cudaSuccess && cudaMemset(ctr_, 0, 64) == cudaSuccess &&
         cudaMalloc((void**) &done_, 64) == cudaSuccess && cudaMemset(done_, 0, 64) == cudaSuccess &&
         cudaHostAlloc((void**) &err_h_, 64, cudaHostAllocMapped) == cudaSuccess &&
         cudaHostGetDevicePointer((void**) &err_d_, err_h_, 0) == cudaSuccess &&
         cudaHostAlloc((void**) &perr_h_, 64, cudaHostAllocMapped) == cudaSuccess &&
         cudaHostGetDevicePointer((void**) &perr_d_, perr_h_, 0) == cudaSuccess;
    if (!ok) { err = "ep peer: device buffers"; return false; }
    std::memset(err_h_, 0, 64);
    std::memset(perr_h_, 0, 64);
    const char* fu = std::getenv("STRATA_EP_FLUSH_US");
    const int us = fu != nullptr ? std::atoi(fu) : 50;
    if (us > 0) {
        int dev_id = 0;
        cudaGetDevice(&dev_id);
        flush_th_ = std::thread([this, us, dev_id] {
            cudaSetDevice(dev_id);
            while (!flush_stop_.load(std::memory_order_acquire)) {
                if (flush_on_.load(std::memory_order_acquire)) {
                    (void) cudaStreamQuery((cudaStream_t) stream_);
                    std::this_thread::sleep_for(std::chrono::microseconds(us));
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(500));
                }
            }
        });
    }
    std::fprintf(stderr, "strata ep peer: %lld layers x %lld experts, region %.1f KiB (inbox slot %.1f KiB), flusher %d us\n",
                 (long long) L_, (long long) NE_, rg_.total / 1024.0, rg_.slot_bytes / 1024.0, us);
    return true;
}

bool EpPeer::capture(int T, int G, std::string& err) {
    namespace K = strata::kernels;
    cudaStream_t s = (cudaStream_t) stream_;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "ep peer: begin capture"; return false; }
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const int64_t capx = MT_ * K_;
    const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    bool ok = true;
    K::ep_bump(ctr_, s);
    for (int64_t l = 0; l < L_ && ok; ++l)
        for (int grp = 0; grp < G && ok; ++grp) {
            const int tb = tb_[grp], n = te_[grp] - tb;
            if (n <= 0) continue;
            const uint32_t ring = (uint32_t) (l * G + grp + 1);
            const int64_t cap = (int64_t) n * K_;
            uint8_t* slot = in_ + (size_t) grp * rg_.slot_bytes;
            K::ep_wait((const uint32_t*) (dev_ + rg_.inflag) + (size_t) ring * 16, ctr_, spin_, err_d_, ring, s);
            static const bool st_on = std::getenv("STRATA_EP_STAMPS") != nullptr;
            uint32_t* st_line = (uint32_t*) (dev_ + rg_.ret) + (size_t) ring * 16;
            if (st_on) K::ep_stamp(st_line, 0, s);
            K::ep_copy_uncached(slot, dev_ + rg_.inbox + (size_t) grp * rg_.slot_bytes, rg_.xq_off + (size_t) n * N_ * 4, s);
            if (st_on) K::ep_stamp(st_line, 1, s);
            int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
            K::resident_plan_ep((const int32_t*) slot, (int) cap, (int) K_, notmine_ + l * NE_, res2_ + l * NE_, 2, (int) NE_,   // (res0: >= 0 where ANOTHER owner holds it: skipped)
                                cache_base_, slot_off_, (long long) blob_, pl, (long long) capx, s, perr_d_);
            if (st_on) K::ep_stamp(st_line, 2, s);
            ok = K::exl3_moe_grouped((const unsigned long long*) (pl + ptr_off), pl + 4, pl, pl + 4 + capx + 1,
                                     pl + 4 + capx + 1 + capx, (int) cap, desc_, (const float*) (slot + rg_.xq_off), N_,
                                     rows_ + (size_t) tb * K_ * N_, N_, scratch_, s, n);
            if (st_on) K::ep_stamp(st_line, 3, s);
            K::ep_send_rows((float*) (dev_ + rg_.rows) + (size_t) tb * K_ * N_, rows_ + (size_t) tb * K_ * N_,
                            (const int32_t*) slot, notmine_ + l * NE_, (int) cap, N_, done_,
                            (uint32_t*) (dev_ + rg_.ret) + (size_t) ring * 16, ctr_, s);
            if (st_on) K::ep_stamp(st_line, 4, s);
        }
    cudaGraph_t gr = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(s, &gr);
    if (!ok || ce != cudaSuccess || gr == nullptr) {
        if (gr) cudaGraphDestroy(gr);
        err = !ok ? "ep peer: the EXL3 grouped experts could not be launched" : std::string("ep peer: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphExec_t ex = nullptr;
    const cudaError_t ie = cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0);
    cudaGraphDestroy(gr);
    if (ie != cudaSuccess) { err = std::string("ep peer: instantiate: ") + cudaGetErrorString(ie); return false; }
    exec_[T][G] = ex;
    return true;
}

bool EpPeer::run_window(int T, int G, std::string& err) {
    if (T < 1 || T > 16 || G < 1 || G > 2 || T > MT_) { err = "ep peer: window shape"; return false; }
    if (exec_[T][G] == nullptr && !capture(T, G, err)) return false;
    flush_on_.store(true, std::memory_order_release);
    if (const cudaError_t le = cudaGraphLaunch((cudaGraphExec_t) exec_[T][G], (cudaStream_t) stream_); le != cudaSuccess) {
        err = std::string("ep peer: launch: ") + cudaGetErrorString(le);
        return false;
    }
    return true;
}

bool EpPeer::finish(std::string& err) {
    const cudaError_t se = cudaStreamSynchronize((cudaStream_t) stream_);
    flush_on_.store(false, std::memory_order_release);
    if (se != cudaSuccess) { err = std::string("ep peer: the window failed: ") + cudaGetErrorString(se); return false; }
    const uint32_t e = *(volatile uint32_t*) err_h_, pe = *(volatile uint32_t*) perr_h_;
    if (e == 0 && pe == 0) return true;
    *(volatile uint32_t*) err_h_ = 0;
    *(volatile uint32_t*) perr_h_ = 0;
    char b[160];
    uint32_t c = 0;
    (void) cudaMemcpy(&c, ctr_, 4, cudaMemcpyDeviceToHost);
    const volatile uint32_t* fin = (const volatile uint32_t*) (host_ + rg_.inflag);
    const volatile uint32_t* frt = (const volatile uint32_t*) (host_ + rg_.ret);
    const auto flag = [&](const volatile uint32_t* p, int r) -> uint32_t { return r < rg_.rings ? p[(size_t) r * 16] : 0u; };
    std::snprintf(b, sizeof b, "ep peer: %s (ring %u, plan error %u; its epoch %u, push flags r1 %u r48 %u, return flags r1 %u r48 %u)",
                  pe ? "an entry this peer does not hold" : "a wait for card 0 ran to its bound", e, pe, c, flag(fin, 1), flag(fin, 48),
                  flag(frt, 1), flag(frt, 48));
    err = b;
    return false;
}

}  // namespace strata::core
