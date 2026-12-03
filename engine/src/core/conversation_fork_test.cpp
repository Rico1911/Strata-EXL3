// #7648: a fork reads a prefix of a parked live state.  conversation_prefix answers 0 there - every id must be part of
// the prompt's prefix - so such a request matched nothing and the entry was never reused, although the engine rewinds a
// live state to any prefix and rereads the tail (it does exactly that for the active conversation).  A fork is a
// borrower (the entry stays parked), and the borrow's mount depth is the donor's deepest checkpoint that is a prefix of
// the prompt - the guard that keeps a borrow from asking for a checkpoint that is not there.  Header-only; no device.
//
// Ported from Strata PR #7657, head d3ea6c577c7668d12b92d3ba10270342900030af (MIT,
// references/port-seeds/strata-7657/conversation_fork_test.cpp).  Local adaptation (I-PORT-NVME): this lane gates the
// fork match on STRATA_SESSION_PARTIAL (see conversation_cache.hpp) while the parked-restore-vs-full-reread parity
// item stays open (I-MEMORY/I-CHECKPOINT), so phase 0) first proves the default-off rules are exactly the pre-port
// ones, then sets the switch and runs the upstream checks unchanged.
#include "strata/core/conversation_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::core;
namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

ConversationCheckpoint state(size_t tokens, int32_t base = 1000) {
    ConversationCheckpoint c;
    for (size_t i = 0; i < tokens; ++i) c.ids.push_back(int32_t(base + i));
    return c;
}

std::vector<int32_t> prompt_of(size_t tokens, size_t fork_at, int32_t base = 1000) {
    std::vector<int32_t> p;
    for (size_t i = 0; i < tokens; ++i) p.push_back(i < fork_at ? int32_t(base + i) : int32_t(500000 + i));
    return p;
}

}  // namespace

int main() {
    // 0) (local adaptation) default: the switch unset, the pre-port rules hold exactly
    {
        check(!conversation_fork_matches_enabled(), "the fork match is off until STRATA_SESSION_PARTIAL=1");
        ConversationCache cache(size_t(1) << 30, 2);
        SavedConversation e;
        e.live = state(4000);
        e.checkpoints.push_back(state(1024));
        e.checkpoints.push_back(state(1500));
        e.cvec = false;
        check(cache.put(std::move(e)), "park the entry");
        const auto prompt = prompt_of(1600, 1200);
        const auto m = cache.best(prompt, {}, false);
        check(m.tokens == 1024, "off: only the checkpoint that is a prefix matches, the live fork is not read");
        check(!m.live, "off: no live-state match at the fork point");
        check(cache.borrows(m), "off: the pre-port checkpoint borrow rule still applies");
        check(cache.mountable_tokens(m, prompt, {}) == 1024, "the deepest checkpoint under the fork point is named");
    }

    set_env("STRATA_SESSION_PARTIAL", "1");
    check(conversation_fork_matches_enabled(), "the switch is on for the upstream checks");

    // 1) the prefix test refuses a fork, the live LCP names it
    {
        const ConversationCheckpoint live = state(4000);
        const auto prompt = prompt_of(1500, 1200);
        check(conversation_prefix(live, prompt, {}) == 0, "a longer state is not a prefix (the old answer)");
        check(conversation_live_lcp(live, prompt, {}) == 1200, "the live LCP is the fork point");
    }
    // 2) the floor and the end rules are the same as for a mounted state
    {
        const ConversationCheckpoint live = state(4000);
        check(conversation_live_lcp(live, prompt_of(900, 500), {}) == 0, "under the floor: no mount");
        const auto whole = prompt_of(4000, 4000);
        check(conversation_live_lcp(live, whole, {}) == 0, "the whole prompt: not a partial mount");
    }
    // 3) a picture below the fork point that the prompt lacks makes the state unusable
    {
        ConversationCheckpoint live = state(4000);
        live.imgs = {{1000, 0xabcull}};
        const auto prompt = prompt_of(1500, 1200);
        check(conversation_live_lcp(live, prompt, {}) == 0, "a picture below the fork point the prompt lacks");
        const std::vector<ConversationImageKey> same{{1000, 0xabcull}};
        check(conversation_live_lcp(live, prompt, same) == 1200, "the same picture passes");
    }
    // 4) a parked entry: a fork is a borrower, its mount depth is the deepest checkpoint that is a prefix
    {
        ConversationCache cache(/*budget*/ size_t(1) << 30, /*slots*/ 2);
        SavedConversation e;
        e.live = state(4000);
        e.checkpoints.push_back(state(1024));
        e.checkpoints.push_back(state(1500));
        e.cvec = false;
        check(cache.put(std::move(e)), "park the entry");
        const auto prompt = prompt_of(1600, 1200);
        const auto m = cache.best(prompt, {}, false);
        check(m.tokens == 1200, "best() finds the fork at its fork point");
        check(m.live, "and names it a live match");
        check(cache.borrows(m), "a fork is a borrower: the parked entry survives");
        check(cache.mountable_tokens(m, prompt, {}) == 1024, "the deepest checkpoint under the fork point");
        const auto mount = cache.borrow_mount(m, prompt, {}, 0);
        check(mount.tokens == 1024 && !mount.live && mount.serial == m.serial && mount.index == m.index,
              "borrow resolves to exact checkpoint and preserves donor identity");
        check(cache.borrow_mount(m, prompt, {}, 1024).tokens == 0,
              "no checkpoint beyond active state: no borrow and no take");
        check(cache.size() == 1 && cache.find(m.serial) != nullptr, "the donor remains parked");
        // the same entry matched whole is still taken, not borrowed (a real request always has a tail past the state:
        // the last prompt token starts the next verify window, so an equal-length prompt matches nothing)
        const auto whole = prompt_of(4008, 4000);
        const auto m2 = cache.best(whole, {}, false);
        check(m2.tokens == 4000, "a whole match");
        check(!cache.borrows(m2), "the same conversation going on is taken");
        // a fork with no checkpoint under its point: nothing to mount, the caller prefills plainly
        ConversationCache c2(/*budget*/ size_t(1) << 30, /*slots*/ 2);
        SavedConversation e2;
        e2.live = state(4000);
        e2.checkpoints.push_back(state(2000));
        e2.cvec = false;
        check(c2.put(std::move(e2)), "park the second entry");
        const auto fork_without_checkpoint = prompt_of(1600, 1200);
        const auto missing = c2.best(fork_without_checkpoint, {}, false);
        check(missing.live && missing.tokens == 1200 && c2.borrows(missing),
              "live fork is recognized even without a mountable checkpoint");
        check(c2.borrow_mount(missing, fork_without_checkpoint, {}, 0).tokens == 0,
              "unmountable borrower becomes a cache miss, not a destructive take");
        check(c2.size() == 1 && c2.find(missing.serial) != nullptr, "unmountable donor is preserved");
        const auto fork_low = prompt_of(1000, 900);
        const auto m3 = c2.best(fork_low, {}, false);
        check(m3.tokens == 0, "under the floor: nothing matches");
    }
    std::printf("conversation_fork_test: %d checks\n", checks);
    return 0;
}
