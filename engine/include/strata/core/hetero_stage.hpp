// include/strata/core/hetero_stage.hpp - P0 native heterogeneous Strata: a layer stage in ANOTHER native runtime.
//
// One logical engine, two processes: the leader (e.g. the HIP build on the R9700s) runs its own stages, a worker (the
// native CUDA SM86 build on the RTX 3080 Ti) runs layers [lb, le) with its own weights, session (KV/GDN/QSA), expert
// cache, graphs and allocator.  Nothing but this shared Win32 file mapping crosses the boundary: each process registers
// it with ITS OWN runtime (cudaHostRegister / hipHostRegister, mapped) and gets its own device pointers into it - no
// vendor pointer, handle or P2P assumption.  Measured transport (engine/tests/hetero/xprobe, 2026-11-30): GPU-raised
// sequence words round trip in ~11 us; a 1-thread wait kernel + non-spinning copy kernels move one 51 KB hand-off row
// round trip in ~42 us (8 rows ~190 us); many blocks spinning on mapped memory cost ~300 us - so exactly one poller per
// side (the Verifier's existing wait_handoff kernel).
//
// Data: H1 (leader stage before -> worker) and H2 (worker -> leader stage after) hold verify-window hand-offs
// (Verifier::handoff_floats per row: R, pending bo, inject) with their ready words (the Verifier's overlapped-split
// flags: the producer's graph raises 1, the consumer's graph waits for >= 1); P_in[2] / P_out[2] hold prompt-chunk
// residuals (Prefill hand-off, D floats per token).  Control: a versioned header and a bounded command ring; the
// leader posts window / commit / prompt-chunk commands in order, the worker executes them in order and counts them
// done.  Every wait is bounded; failures are explicit errors (never a silent fallback to a dual-GPU result).
#pragma once
#include <mutex>
#include <cstdint>
#include <string>

namespace strata::core {

constexpr uint32_t kHeteroVersion = 2;   // 2: HeteroGeom::ep_bytes (control fields moved by 8 bytes)
constexpr uint32_t kHeteroRing = 64;
constexpr int kHeteroMaxT = 16;   // tokens a window command carries (kVerifyMaxT)

enum class HeteroOp : uint32_t { None = 0, Window = 1, Commit = 2, Prefill = 3, Reset = 4, EpPrefill = 5, Quit = 9 };

struct HeteroCmd {
    uint32_t seq = 0;        // 1, 2, 3, ... (the leader's post count when it was posted)
    uint32_t op = 0;         // HeteroOp
    int32_t T = 0;           // window rows / prompt-chunk tokens
    int32_t n_keep = 0;      // Commit: the rows the window keeps
    int64_t pos0 = 0;        // first position
    int32_t buf = 0;         // Prefill: the P_in / P_out buffer (0/1)
    int32_t pad = 0;
    int32_t tokens[kHeteroMaxT] = {};
};

struct HeteroGeom {
    int64_t lb = 0, le = 0;          // the worker's layers
    int64_t rows = 0;                // window hand-off rows (H1/H2 capacity)
    int64_t handoff_floats = 0;      // per window row
    int64_t pf_tokens = 0;           // prompt chunk capacity (0: no prompt path)
    int64_t pf_floats = 0;           // per prompt token (Prefill's D)
    int64_t ep_bytes = 0;            // C-EP-TRANSPORT: the expert-parallel region (ep_peer.hpp EpRegion), 0: none
};

class HeteroStage {
public:
    HeteroStage() = default;
    HeteroStage(const HeteroStage&) = delete;
    HeteroStage& operator=(const HeteroStage&) = delete;
    ~HeteroStage();

    // ---- leader: create the mapping, start the worker (`worker_cmdline`: the worker executable and its arguments; it
    // receives STRATA_HETERO_WORKER=<mapping> in its environment), wait for it to come up (bounded).
    bool open_leader(const HeteroGeom& g, const std::string& worker_cmdline, std::string& err);
    // ---- worker: open the mapping named by STRATA_HETERO_WORKER, register it with this runtime.
    bool open_worker(const char* name, std::string& err);
    bool leader() const { return leader_; }
    const HeteroGeom& geom() const { return geom_; }

    // this runtime's host / device views of the shared regions
    float* h1_host() const; float* h1_dev() const; float* h2_host() const; float* h2_dev() const;
    uint32_t* f1_host() const; uint32_t* f1_dev() const; uint32_t* f2_host() const; uint32_t* f2_dev() const;
    float* pin_host(int b) const; float* pout_host(int b) const;
    uint8_t* ep_host() const; uint8_t* ep_dev() const;   // the expert-parallel region (null without one)
    uint8_t* map_host() const { return view_; }          // the registered range's start (a device alias is taken of it)
    /// A second view of the same shared pages, registered with card `dev` current (HIP: a range registered while card 0 was
    /// current is not reliably reachable from another card - hetero12-14, hyb3/hyb4).  Out: its host view and that card's
    /// device pointer to it (the whole mapping; add a region's offset).  Released with this object.
    bool view_for_device(int dev, uint8_t** host, uint8_t** devp, std::string& err);

    // ---- leader commands (ordered).  post_window resets H2's ready word before the worker can raise it, so the
    // stage after the worker never sees the previous window's word.
    bool post_window(int T, const int32_t* tokens, int64_t pos0, std::string& err);
    bool post_commit(int n_keep, std::string& err);
    bool post_prefill(int T, int64_t pos0, int buf, std::string& err);
    /// A new sequence: the worker zeroes its session (recurrent GDN/conv state, QSA caches, PLE history) as the
    /// leader's session_zero does for its own stages - ordered before the sequence's first chunk by the ring.
    bool post_reset(std::string& err);
    /// C-EP-TRANSPORT: an expert-parallel window of T rows in G groups for the peer worker (n_keep carries G).
    bool post_ep_window(int T, int G, std::string& err);
    /// hybrid split EP: compute the prompt area's rows (its header is written); then wait_for(seq)
    bool post_ep_prefill(uint32_t& seq, std::string& err);
    /// until the worker has done command `seq` (bounded)
    bool wait_for(uint32_t seq, std::string& err, int timeout_ms = 60000);
    bool wait_done(std::string& err, int timeout_ms = 120000);   // every posted command executed
    // ---- worker: the next command in order (false on timeout / quit / leader gone), then report it
    bool next_cmd(HeteroCmd& c, int timeout_ms);
    void done(const HeteroCmd& c, bool ok, const std::string& err);
    void ready();   // the worker finished loading

    uint64_t posted() const { return posted_; }
    /// STRATA_HETERO_STAGED=1 (correctness control, leader): the stage after the worker reads its window input from an
    /// ordinary pinned buffer (cudaHostAlloc Mapped|Portable, as the engine's own layer split) that the leader's host
    /// fills from H2 after the worker has executed the window - no registered-mapping read and no flag wait on the GPU.
    bool staged() const { return staged_host_ != nullptr; }
    const float* h2_in_dev() const { return staged_dev_ != nullptr ? staged_dev_ : h2_dev(); }
    void stage_h2(int T);   // host copy H2 -> staging buffer (T rows)

private:
    bool post(const HeteroCmd& c, std::string& err, uint32_t* seq_out = nullptr);
    bool map_and_register(std::string& err);
    bool leader_ = false;
    HeteroGeom geom_{};
    std::string name_;
    void* map_ = nullptr;        // HANDLE
    void* process_ = nullptr;    // the worker (leader side)
    uint8_t* view_ = nullptr;    // host view
    uint8_t* view2_ = nullptr;   // view_for_device's second view (registered on its card)
    std::mutex post_mu_;         // post(): the decode loop and the prompt thread (hybrid split EP) both post
    uint8_t* dview2_ = nullptr;  // ... that card's device pointer to it
    uint8_t* dview_ = nullptr;   // this runtime's device pointer to the same bytes
    uint64_t bytes_ = 0;
    uint64_t posted_ = 0;
    uint64_t consumed_ = 0;      // worker side
    bool registered_ = false;
    float* staged_host_ = nullptr;
    float* staged_dev_ = nullptr;
};

}  // namespace strata::core
