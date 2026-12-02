// include/strata/core/ep_peer.hpp - C-EP-TRANSPORT: an expert-parallel PEER in another native runtime's process.
//
// Three-owner EXL3 expert parallelism: card 0 (HIP, the leader) runs every layer and computes the experts it holds;
// card 1 (HIP, same process) is the Verifier's in-process peer (--expert-parallel-device); a third owner - the native
// CUDA worker on the RTX 3080 Ti - holds the remaining (layer, expert) pairs and runs this class.  Per window and
// layer: card 0 pushes the routed ids and the f32 rows the experts read into this peer's inbox (the shared mapping)
// and raises the ring's push flag to its epoch; this peer's window graph waits for the flag, copies the inbox past
// its caches, plans ITS entries (resident_plan_ep role 2 with an all-absent res0), runs exl3_moe_grouped on its own
// cache, sends the UNWEIGHTED rows of its entries into the mapping and raises the ring's return flag.  Card 0 waits for
// it after its own experts, DMAs the rows into device memory and copies them into the combine's parts.
//
// The region is part of the HeteroStage mapping (HeteroGeom::ep_bytes); EpRegion gives both sides the same offsets.
// Every wait is bounded (ep_wait), and a flusher thread queries this peer's stream while a window is in flight: the
// Windows runtimes batch submitted commands on the host (xprobe_d2d: a 48-layer ping-pong stalls ~10 times per window
// without it).
//
// Provenance (PROVENANCE-HYBRID-EP.md items 8, 11): the protocol is Strata f0b548f's two-card EP transport (ep_kernels.cu,
// the HIP port of upstream Strata PR #1798, MIT); the compute is Strata's exl3_moe_grouped; the process/mapping is Strata's
// HeteroStage.  New here: the cross-process (CUDA worker <-> HIP leader) glue - no reference implements it.  Port candidates:
// nasone32 Strata-EXL3-fork fa3a1e1 src/kernels/exl3_peer_output.cpp (fp16 rows, abort word); ExLlamaV3 exl3_mgemm (prompt).
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "strata/core/exl3_format.hpp"

namespace strata::core {

struct EpRegion {
    uint64_t slot_bytes = 0;   // one inbox slot: ids (MT*K int32, 256-aligned) then f32 rows (MT*N floats)
    uint64_t xq_off = 0;       // the rows' offset inside a slot
    uint64_t inbox = 0;        // 2 slots (group 0 / 1)
    uint64_t inflag = 0;       // a 64-byte line per ring
    uint64_t rows = 0;         // MT*K*N floats: the peer's rows, entry-major
    uint64_t ret = 0;          // a 64-byte line per ring
    uint64_t total = 0;
    int rings = 0;
};
EpRegion ep_region(int64_t n_layers, int64_t max_t, int64_t k, int64_t n_embd);

// Hybrid split EP, the worker's PROMPT share (STRATA_SPLIT_EP_TI_PF): an area after the EpRegion.  The leader gathers a prompt
// chunk's fp16 token rows routed to the worker's experts into `x`, lists the experts with their row offsets / counts and every
// row's compact token; the worker writes the UNWEIGHTED f32 rows into `y` (row order = the leader's [cpu_at, T*K) tail).
struct EpPfHdr {   // at `hdr`; written by the leader before every command
    int64_t max_tokens, max_rows, n_embd, n_expert;
    int64_t layer, n_tokens, n_rows, n_exp;
};
struct EpPfLayout { uint64_t hdr = 0, exps = 0, offs = 0, cnts = 0, rt = 0, x = 0, y = 0, total = 0; };
// (max_rows: the rows one command carries - the leader sends a layer's rows in batches of whole experts up to it)
EpPfLayout ep_pf_layout(uint64_t base, int64_t max_tokens, int64_t max_rows, int64_t n_embd, int64_t n_expert);

class EpPeer {
public:
    EpPeer() = default;
    EpPeer(const EpPeer&) = delete;
    EpPeer& operator=(const EpPeer&) = delete;
    ~EpPeer();
    /// `dev` / `host`: this runtime's device alias and the host view of the EP region; `res2_host`: [n_layers * n_expert]
    /// slot or -1 for the pairs THIS peer holds; `slot_off_dev`: per-slot byte offsets (device), null = slot * blob.
    bool init(uint8_t* dev, uint8_t* host, int64_t n_layers, int64_t n_expert, int64_t k, int64_t n_embd, int64_t max_t,
              const std::vector<int32_t>& res2_host, const uint8_t* cache_base, const unsigned long long* slot_off_dev,
              int64_t blob, const Exl3ExpertDesc& desc, std::string& err, int64_t region_layers = 0);
    // (region_layers: the leader's model layer count the shared region is laid out with, when this peer walks fewer -
    //  a layer split's stage; 0 = n_layers)
    /// One leader window of T rows in G groups: (capture on first use, then) launch the peer's window graph.
    bool run_window(int T, int G, std::string& err);
    /// After the leader's window: the peer's graph finished (bounded), its wait error word is clean.
    bool finish(std::string& err);

private:
    bool capture(int T, int G, std::string& err);
    EpRegion rg_{};
    uint8_t* dev_ = nullptr;
    uint8_t* host_ = nullptr;
    int64_t L_ = 0, NE_ = 0, K_ = 0, N_ = 0, MT_ = 0;
    Exl3ExpertDesc desc_{};
    const uint8_t* cache_base_ = nullptr;
    const unsigned long long* slot_off_ = nullptr;
    int64_t blob_ = 0;
    void* stream_ = nullptr;
    int32_t* res2_ = nullptr;     // device: this peer's table
    int32_t* absent_ = nullptr;   // device: all -1 (the plan's res0)
    int32_t* notmine_ = nullptr;  // device: -1 where this peer holds the pair, 0 elsewhere (ep_send_rows' res0)
    int32_t* plan_ = nullptr;     // device: 2 groups' plans
    int64_t plan_i32_ = 0;
    uint8_t* in_ = nullptr;       // device: 2 inbox slots
    float* rows_ = nullptr;       // device: computed rows
    void* scratch_ = nullptr;
    uint32_t* ctr_ = nullptr;     // device: this peer's window epoch
    uint32_t* done_ = nullptr;    // device: ep_send_rows' group counter
    uint32_t* err_h_ = nullptr; uint32_t* err_d_ = nullptr;
    uint32_t* perr_h_ = nullptr; uint32_t* perr_d_ = nullptr;
    void* exec_[17][3] = {};      // cudaGraphExec_t per (T, G)
    uint32_t spin_ = 2000000;
    std::thread flush_th_;
    std::atomic<bool> flush_on_{false}, flush_stop_{false};
};

}  // namespace strata::core
