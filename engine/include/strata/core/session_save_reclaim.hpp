// Optional SAVE admission: free reconstructible host caches, never the live device state.
#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"

namespace strata::core {

struct SessionSaveReclaimed {
    size_t checkpoints = 0, parked = 0, bytes = 0;
};

// Called BEFORE session_save_checkpoints selects pointers into chain. Probe after each
// eviction: freed capacity is not necessarily physical RAM returned by the allocator.
// No allocation is needed here. Unknown telemetry / sizes cannot justify cache eviction.
// Preserve every explicit pin and exactly the checkpoints the file would select: the deepest alone by
// default, the whole spaced set once STRATA_SESSION_CKPT_EVERY asks for more than one.
template<class Probe>
SessionSaveReclaimed session_save_reclaim(std::vector<ConversationCheckpoint>& chain,
                                        ConversationCache& cache, const SessionSaveLive& live,
                                        uint64_t floor, Probe available) {
    SessionSaveReclaimed out;
    // Indices, not pointers: every erase below invalidates pointers into `chain`, and a kept index shifts by the
    // erases before it. The protected set is exactly session_checkpoints_select's - erasing a selected checkpoint
    // here would save a file whose resume points reclamation was supposed to keep.
    const ConversationCheckpoint* sel[kSessionCheckpointsMax];
    const size_t nsel = session_checkpoints_select(chain, sel);
    size_t keep[kSessionCheckpointsMax];
    for (size_t i = 0; i < nsel; ++i) keep[i] = static_cast<size_t>(sel[i] - chain.data());
    const uint64_t need = session_save_peak_bytes(sel, nsel, live);   // every selected checkpoint, exactly once
    auto room = available();
    auto done = [&] { return !room || need == UINT64_MAX || conversation_memory_admit(room, need, floor); };
    if (done()) return out;
    if (cache.retained_bytes()) {
        out.bytes += cache.retained_bytes();
        { auto unused = cache.take_reuse(); }
        room = available();
        if (done()) return out;
    }
    while (true) {
        const size_t before = cache.bytes();
        if (!cache.evict_oldest()) break; // pinned conversations stay parked
        ++out.parked;
        out.bytes += before - cache.bytes();
        room = available();
        if (done()) return out;
    }
    // Erase from the back to preserve order, ties and every selected checkpoint's storage.
    for (size_t i = chain.size(); i-- > 0;) {
        bool kept = false;
        for (size_t s = 0; s < nsel; ++s) if (keep[s] == i) { kept = true; break; }
        if (kept || chain[i].pinned) continue;
        out.bytes += chain[i].bytes();
        chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(i));
        for (size_t s = 0; s < nsel; ++s) if (keep[s] > i) --keep[s];   // revalidate the kept indices after the erase
        ++out.checkpoints;
        room = available();
        if (done()) break;
    }
    return out;
}

} // namespace strata::core
