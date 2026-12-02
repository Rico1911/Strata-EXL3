// src/core/hetero_stage.cpp - see include/strata/core/hetero_stage.hpp
#include "strata/core/hetero_stage.hpp"

#include <cuda_runtime.h>   // (the HIP build maps these names to HIP through the compat layer: each process its own runtime)

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::core {
namespace {

constexpr uint32_t kMagic = 0x53484554u;   // "SHET"
constexpr uint64_t kAlign = 65536;
uint64_t up(uint64_t x) { return (x + kAlign - 1) / kAlign * kAlign; }

struct Ctrl {   // one writer per word group, 64-byte lines between writers
    uint32_t magic, version;                     // leader writes once
    HeteroGeom geom;                             // leader writes once
    uint32_t _a[16];
    volatile uint32_t worker_ready;  uint32_t _b[15];   // worker
    volatile uint32_t posted;        uint32_t _c[15];   // leader: commands posted
    volatile uint32_t done;          uint32_t _d[15];   // worker: commands executed
    volatile uint32_t failed;        uint32_t _e[15];   // worker: a command failed (sticky)
    volatile uint32_t f1;            uint32_t _f[15];   // H1 ready word (leader stage's graph raises, worker's waits)
    volatile uint32_t f2;            uint32_t _g[15];   // H2 ready word (worker's graph raises, leader's next stage waits)
    char err[512];
};
constexpr uint64_t kCtrlBytes = 8192;
constexpr uint64_t kRingOff = kCtrlBytes;
static_assert(sizeof(Ctrl) <= kCtrlBytes, "hetero control page");

struct Layout {
    uint64_t h1 = 0, h2 = 0, pin[2] = {}, pout[2] = {}, ep = 0, total = 0;
};
Layout layout_of(const HeteroGeom& g) {
    Layout l;
    const uint64_t hb = (uint64_t) g.rows * (uint64_t) g.handoff_floats * 4;
    const uint64_t pb = (uint64_t) g.pf_tokens * (uint64_t) g.pf_floats * 4;
    uint64_t o = up(kRingOff + kHeteroRing * sizeof(HeteroCmd));
    l.h1 = o; o = up(o + hb);
    l.h2 = o; o = up(o + hb);
    for (int b = 0; b < 2; ++b) { l.pin[b] = o; o = up(o + pb); }
    for (int b = 0; b < 2; ++b) { l.pout[b] = o; o = up(o + pb); }
    l.ep = o; o = up(o + (uint64_t) g.ep_bytes);
    l.total = o;
    return l;
}
Ctrl* ctrl(uint8_t* v) { return reinterpret_cast<Ctrl*>(v); }
HeteroCmd* ring(uint8_t* v) { return reinterpret_cast<HeteroCmd*>(v + kRingOff); }

}  // namespace

HeteroStage::~HeteroStage() {
#if defined(_WIN32)
    if (leader_ && view_ != nullptr && process_ != nullptr) {   // ask the worker to stop, bounded
        std::string e;
        HeteroCmd q;
        q.op = (uint32_t) HeteroOp::Quit;
        (void) post(q, e);
        WaitForSingleObject((HANDLE) process_, 10000);
        DWORD code = 0;
        if (GetExitCodeProcess((HANDLE) process_, &code) && code == STILL_ACTIVE) TerminateProcess((HANDLE) process_, 9);
    }
    if (staged_host_ != nullptr) (void) cudaFreeHost(staged_host_);
    if (view2_ != nullptr) { (void) cudaHostUnregister(view2_); UnmapViewOfFile(view2_); view2_ = nullptr; }
    if (registered_) (void) cudaHostUnregister(view_);
    if (view_ != nullptr) UnmapViewOfFile(view_);
    if (map_ != nullptr) CloseHandle((HANDLE) map_);
    if (process_ != nullptr) CloseHandle((HANDLE) process_);
#endif
}

bool HeteroStage::view_for_device(int dev, uint8_t** host, uint8_t** devp, std::string& err) {
#if defined(_WIN32)
    if (view2_ == nullptr) {
        view2_ = (uint8_t*) MapViewOfFile((HANDLE) map_, FILE_MAP_ALL_ACCESS, 0, 0, bytes_);
        if (view2_ == nullptr) { err = "hetero: second view: MapViewOfFile failed " + std::to_string(GetLastError()); return false; }
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(dev);
        cudaError_t e = cudaHostRegister(view2_, (size_t) bytes_, cudaHostRegisterMapped);
        void* d = nullptr;
        if (e == cudaSuccess) {
            e = cudaHostGetDevicePointer(&d, view2_, 0);
            if (e != cudaSuccess || d == nullptr) (void) cudaHostUnregister(view2_);
        }
        cudaSetDevice(prev);
        if (e != cudaSuccess || d == nullptr) {
            UnmapViewOfFile(view2_);
            view2_ = nullptr;
            err = std::string("hetero: second view on card ") + std::to_string(dev) + ": " + cudaGetErrorString(e);
            return false;
        }
        dview2_ = (uint8_t*) d;
    }
    *host = view2_;
    *devp = dview2_;
    return true;
#else
    (void) dev; (void) host; (void) devp;
    err = "hetero: Windows only for now";
    return false;
#endif
}

bool HeteroStage::map_and_register(std::string& err) {
    // mapped, portable: the device pointer is this runtime's view of the shared pages (no copy engine needed to read it)
    cudaError_t e = cudaHostRegister(view_, (size_t) bytes_, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (e != cudaSuccess) { err = std::string("hetero: host register: ") + cudaGetErrorString(e); return false; }
    registered_ = true;
    e = cudaHostGetDevicePointer((void**) &dview_, view_, 0);
    if (e != cudaSuccess) { err = std::string("hetero: device pointer: ") + cudaGetErrorString(e); return false; }
    return true;
}

bool HeteroStage::open_leader(const HeteroGeom& g, const std::string& worker_cmdline, std::string& err) {
#if defined(_WIN32)
    leader_ = true;
    geom_ = g;
    const Layout l = layout_of(g);
    bytes_ = l.total;
    name_ = "Local\\strata-hetero-" + std::to_string(GetCurrentProcessId());
    map_ = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, (DWORD) (bytes_ >> 32), (DWORD) bytes_, name_.c_str());
    if (map_ == nullptr) { err = "hetero: CreateFileMapping failed " + std::to_string(GetLastError()); return false; }
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        CloseHandle((HANDLE) map_); map_ = nullptr;
        err = "hetero: refusing to overwrite an existing shared mapping"; return false;
    }
    view_ = (uint8_t*) MapViewOfFile((HANDLE) map_, FILE_MAP_ALL_ACCESS, 0, 0, bytes_);
    if (view_ == nullptr) { err = "hetero: MapViewOfFile failed " + std::to_string(GetLastError()); return false; }
    std::memset(view_, 0, kCtrlBytes + kHeteroRing * sizeof(HeteroCmd));
    Ctrl* c = ctrl(view_);
    c->geom = g;
    c->version = kHeteroVersion;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    c->magic = kMagic;
    if (!map_and_register(err)) return false;
    // the worker: no inherited handles; it opens the mapping by name (environment: STRATA_HETERO_WORKER)
    SetEnvironmentVariableA("STRATA_HETERO_WORKER", name_.c_str());
    std::string cmd = worker_cmdline;
    STARTUPINFOA si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi);
    SetEnvironmentVariableA("STRATA_HETERO_WORKER", nullptr);   // (only the child carries it)
    if (!ok) { err = "hetero: cannot start the worker (" + std::to_string(GetLastError()) + "): " + worker_cmdline; return false; }
    CloseHandle(pi.hThread);
    process_ = pi.hProcess;
    const auto t0 = std::chrono::steady_clock::now();
    while (c->worker_ready == 0) {   // the worker loads its layers: bounded (10 min), and it must stay alive
        if (WaitForSingleObject((HANDLE) process_, 0) == WAIT_OBJECT_0) {
            err = std::string("hetero: the worker exited while loading: ") + c->err;
            return false;
        }
        if (std::chrono::steady_clock::now() - t0 > std::chrono::minutes(10)) { err = "hetero: the worker did not come up in 10 min"; return false; }
        Sleep(5);
    }
    if (c->failed) { err = std::string("hetero: the worker failed: ") + c->err; return false; }
    // The stage after the worker reads a HOST-STAGED copy of H2 by default: the only transfer validated correct so far
    // (hetero11: tokens = HIP dual control).  Reading H2 straight from this registered mapping on the other AMD device gave
    // wrong logits (hetero9 NaN with the flag wait, hetero12-14 finite but wrong from token 0) although the host sees
    // correct bytes - an open visibility question.  STRATA_HETERO_STAGED=0: the direct read (diagnostic only).
    if (const char* sv = std::getenv("STRATA_HETERO_STAGED"); g.rows * g.handoff_floats > 0 && (sv == nullptr || sv[0] != '0')) {   // (an EP peer has no hand-off rows)
        const size_t sb = (size_t) g.rows * (size_t) g.handoff_floats * 4;
        if (cudaHostAlloc((void**) &staged_host_, sb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &staged_dev_, staged_host_, 0) != cudaSuccess) {
            err = "hetero: STRATA_HETERO_STAGED: the staging buffer allocation failed";
            return false;
        }
        std::memset(staged_host_, 0xFF, sb);   // poison (NaN) until the first window is staged
        std::fprintf(stderr, "strata hetero: the next stage reads a host-staged copy of H2 (%.1f KiB; STRATA_HETERO_STAGED=0: the direct read)\n", sb / 1024.0);
    }
    std::fprintf(stderr, "strata hetero: native worker up for layers %lld-%lld (%.1f MiB shared: hand-off %lld rows, prompt %lld tokens)\n",
                 (long long) g.lb, (long long) g.le - 1, bytes_ / 1048576.0, (long long) g.rows, (long long) g.pf_tokens);
    return true;
#else
    (void) g; (void) worker_cmdline;
    err = "hetero: Windows only for now";
    return false;
#endif
}

bool HeteroStage::open_worker(const char* name, std::string& err) {
#if defined(_WIN32)
    leader_ = false;
    name_ = name;
    map_ = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name);
    if (map_ == nullptr) { err = "hetero worker: OpenFileMapping failed " + std::to_string(GetLastError()); return false; }
    uint8_t* probe = (uint8_t*) MapViewOfFile((HANDLE) map_, FILE_MAP_ALL_ACCESS, 0, 0, kCtrlBytes);
    if (probe == nullptr) { err = "hetero worker: MapViewOfFile failed"; return false; }
    const Ctrl* pc = ctrl(probe);
    if (pc->magic != kMagic || pc->version != kHeteroVersion) {
        UnmapViewOfFile(probe);
        err = "hetero worker: protocol mismatch (magic/version)";
        return false;
    }
    geom_ = pc->geom;
    UnmapViewOfFile(probe);
    bytes_ = layout_of(geom_).total;
    view_ = (uint8_t*) MapViewOfFile((HANDLE) map_, FILE_MAP_ALL_ACCESS, 0, 0, bytes_);
    if (view_ == nullptr) { err = "hetero worker: MapViewOfFile (full) failed"; return false; }
    return map_and_register(err);
#else
    (void) name;
    err = "hetero: Windows only for now";
    return false;
#endif
}

float* HeteroStage::h1_host() const { return (float*) (view_ + layout_of(geom_).h1); }
void HeteroStage::stage_h2(int T) {
    if (staged_host_ != nullptr) std::memcpy(staged_host_, h2_host(), (size_t) T * (size_t) geom_.handoff_floats * 4);
}
uint8_t* HeteroStage::ep_host() const { return geom_.ep_bytes > 0 ? view_ + layout_of(geom_).ep : nullptr; }
uint8_t* HeteroStage::ep_dev() const { return geom_.ep_bytes > 0 ? dview_ + layout_of(geom_).ep : nullptr; }
float* HeteroStage::h1_dev() const { return (float*) (dview_ + layout_of(geom_).h1); }
float* HeteroStage::h2_host() const { return (float*) (view_ + layout_of(geom_).h2); }
float* HeteroStage::h2_dev() const { return (float*) (dview_ + layout_of(geom_).h2); }
uint32_t* HeteroStage::f1_host() const { return (uint32_t*) &ctrl(view_)->f1; }
uint32_t* HeteroStage::f1_dev() const { return (uint32_t*) ((uint8_t*) &ctrl(view_)->f1 - view_ + dview_); }
uint32_t* HeteroStage::f2_host() const { return (uint32_t*) &ctrl(view_)->f2; }
uint32_t* HeteroStage::f2_dev() const { return (uint32_t*) ((uint8_t*) &ctrl(view_)->f2 - view_ + dview_); }
float* HeteroStage::pin_host(int b) const { return (float*) (view_ + layout_of(geom_).pin[b & 1]); }
float* HeteroStage::pout_host(int b) const { return (float*) (view_ + layout_of(geom_).pout[b & 1]); }

bool HeteroStage::post(const HeteroCmd& c0, std::string& err, uint32_t* seq_out) {
    std::lock_guard<std::mutex> lk(post_mu_);
    Ctrl* c = ctrl(view_);
    if (c->failed) { err = std::string("hetero: the worker failed: ") + c->err; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    while (posted_ - c->done >= kHeteroRing) {   // ring full: bounded wait
#if defined(_WIN32)
        if (process_ != nullptr && WaitForSingleObject((HANDLE) process_, 0) == WAIT_OBJECT_0) { err = "hetero: the worker is gone"; return false; }
#endif
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120)) { err = "hetero: the worker's ring stayed full for 120 s"; return false; }
        std::this_thread::yield();
    }
    HeteroCmd cmd = c0;
    cmd.seq = (uint32_t) (posted_ + 1);
    ring(view_)[posted_ % kHeteroRing] = cmd;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ++posted_;
    c->posted = (uint32_t) posted_;
    if (seq_out != nullptr) *seq_out = cmd.seq;
    return true;
}

bool HeteroStage::post_window(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    if (T < 1 || T > kHeteroMaxT || T > geom_.rows) { err = "hetero: window size out of range"; return false; }
    *(volatile uint32_t*) f2_host() = 0;   // before the worker can raise it for this window
    std::atomic_thread_fence(std::memory_order_seq_cst);
    HeteroCmd c;
    c.op = (uint32_t) HeteroOp::Window;
    c.T = T;
    c.pos0 = pos0;
    for (int i = 0; i < T; ++i) c.tokens[i] = tokens != nullptr ? tokens[i] : 0;
    return post(c, err);
}
bool HeteroStage::post_commit(int n_keep, std::string& err) {
    HeteroCmd c;
    c.op = (uint32_t) HeteroOp::Commit;
    c.n_keep = n_keep;
    return post(c, err);
}
bool HeteroStage::post_prefill(int T, int64_t pos0, int buf, std::string& err) {
    if (T < 1 || T > geom_.pf_tokens) { err = "hetero: prompt chunk out of range"; return false; }
    HeteroCmd c;
    c.op = (uint32_t) HeteroOp::Prefill;
    c.T = T;
    c.pos0 = pos0;
    c.buf = buf & 1;
    return post(c, err);
}
bool HeteroStage::post_ep_window(int T, int G, std::string& err) {
    HeteroCmd c;
    c.op = (uint32_t) HeteroOp::Window;
    c.T = T;
    c.n_keep = G;
    return post(c, err);
}
bool HeteroStage::post_ep_prefill(uint32_t& seq, std::string& err) {
    HeteroCmd c;
    c.op = (uint32_t) HeteroOp::EpPrefill;
    return post(c, err, &seq);
}
bool HeteroStage::wait_for(uint32_t seq, std::string& err, int timeout_ms) {
    Ctrl* c = ctrl(view_);
    const auto t0 = std::chrono::steady_clock::now();
    while (c->done < seq) {
        if (c->failed) { err = std::string("hetero: the worker failed: ") + c->err; return false; }
#if defined(_WIN32)
        if (process_ != nullptr && WaitForSingleObject((HANDLE) process_, 0) == WAIT_OBJECT_0) { err = "hetero: the worker is gone"; return false; }
#endif
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) { err = "hetero: the worker did not finish in time"; return false; }
        std::this_thread::yield();
    }
    if (c->failed) { err = std::string("hetero: the worker failed: ") + c->err; return false; }
    return true;
}
bool HeteroStage::post_reset(std::string& err) {
    HeteroCmd c;
    c.op = (uint32_t) HeteroOp::Reset;
    return post(c, err);
}
bool HeteroStage::wait_done(std::string& err, int timeout_ms) {
    Ctrl* c = ctrl(view_);
    const auto t0 = std::chrono::steady_clock::now();
    while (c->done < (uint32_t) posted_) {
        if (c->failed) { err = std::string("hetero: the worker failed: ") + c->err; return false; }
#if defined(_WIN32)
        if (process_ != nullptr && WaitForSingleObject((HANDLE) process_, 0) == WAIT_OBJECT_0) { err = "hetero: the worker is gone"; return false; }
#endif
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) { err = "hetero: the worker did not finish in time"; return false; }
        std::this_thread::yield();
    }
    if (c->failed) { err = std::string("hetero: the worker failed: ") + c->err; return false; }
    return true;
}
bool HeteroStage::next_cmd(HeteroCmd& out, int timeout_ms) {
    Ctrl* c = ctrl(view_);
    const auto t0 = std::chrono::steady_clock::now();
    while (c->posted <= (uint32_t) consumed_) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) return false;
        std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    out = ring(view_)[consumed_ % kHeteroRing];
    ++consumed_;
    return out.op != (uint32_t) HeteroOp::Quit;
}
void HeteroStage::done(const HeteroCmd& cmd, bool ok, const std::string& err) {
    Ctrl* c = ctrl(view_);
    if (!ok) {
        std::snprintf(c->err, sizeof c->err, "%s", err.c_str());
        std::atomic_thread_fence(std::memory_order_seq_cst);
        c->failed = 1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    c->done = cmd.seq;
}
void HeteroStage::ready() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ctrl(view_)->worker_ready = 1;
}

}  // namespace strata::core
