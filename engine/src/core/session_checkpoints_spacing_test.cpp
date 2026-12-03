// STRATA_SESSION_CKPT_EVERY: which checkpoints a session file keeps.  Unset or 0: the deepest alone (the behaviour
// before the knob).  N: the deepest plus any at least N tokens apart from what is already kept, capped at 8.
// Ported from upstream Strata #7652 (MIT) head c1a05f7eb159b72ee96bda02605ec6d75bda2a98 and extended here: the kept
// checkpoints get unequal payloads and the admission must be asked for EXACTLY the base peak plus two copies of
// every kept checkpoint - each one counted once, the deepest not twice, the shallowest not omitted - and a refusal
// must ask for that same exact number while copying nothing.
#include "strata/core/conversation_file.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::core::ConversationCheckpoint;
using strata::core::SavedConversation;

static int failures = 0;

static void check(bool ok, const char* what, size_t got, size_t want) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s: got %zu, want %zu\n", what, got, want);
}

static void set_every(const char* v) {
#ifdef _WIN32
    _putenv_s("STRATA_SESSION_CKPT_EVERY", v == nullptr ? "" : v);
#else
    if (v == nullptr) unsetenv("STRATA_SESSION_CKPT_EVERY"); else setenv("STRATA_SESSION_CKPT_EVERY", v, 1);
#endif
}

// A chain of checkpoints at these depths; each one's tokens are distinct so nothing else can merge them, and each
// carries a state block proportional to its depth so no two checkpoints have the same byte size.
static std::vector<ConversationCheckpoint> chain_of(const std::vector<size_t>& depths, bool pinned_last_only = false) {
    std::vector<ConversationCheckpoint> chain(depths.size());
    for (size_t i = 0; i < depths.size(); ++i) {
        chain[i].ids.resize(depths[i]);
        for (size_t k = 0; k < depths[i]; ++k) chain[i].ids[k] = (int32_t) (k * 31 + (int64_t) i * 7);
        chain[i].gdn.assign(depths[i] * 8 + 16, 3);   // unequal sizes: exact accounting cannot hide a double count
        chain[i].pinned = !pinned_last_only || i + 1 == depths.size();
    }
    return chain;
}

static strata::core::SessionSaveLive live_for_peak() {
    strata::core::SessionSaveLive live;
    live.state_bytes = 1u << 20;
    live.tokens = 20000;
    return live;
}

static std::vector<int64_t> depths_of(const std::vector<ConversationCheckpoint>& saved) {
    std::vector<int64_t> d;
    for (const auto& c : saved) d.push_back((int64_t) c.ids.size());
    return d;
}

static bool contains(const std::vector<int64_t>& v, int64_t x) {
    for (int64_t y : v) if (y == x) return true;
    return false;
}

static bool sorted(const std::vector<int64_t>& v) {
    for (size_t i = 1; i < v.size(); ++i) if (v[i] < v[i - 1]) return false;
    return true;
}

static bool spaced(const std::vector<int64_t>& v, int64_t every) {
    for (size_t i = 1; i < v.size(); ++i) if (v[i] - v[i - 1] < every) return false;
    return true;
}

// base peak (no checkpoint) plus two copies of every kept checkpoint, summed independently of the engine's order
static uint64_t exact_peak(const std::vector<ConversationCheckpoint>& saved, const strata::core::SessionSaveLive& live) {
    uint64_t need = strata::core::session_save_peak_bytes(nullptr, live);
    for (const auto& c : saved) need += 2 * (uint64_t) c.bytes();
    return need;
}

int main() {
    const std::vector<size_t> depths{1024, 4096, 8192, 12000, 20000};
    const auto chain = chain_of(depths);

    set_every(nullptr);
    auto saved = strata::core::session_checkpoints_to_save(chain);
    check(saved.size() == 1, "unset keeps the deepest alone", saved.size(), 1);
    check(saved.size() == 1 && (int64_t) saved[0].ids.size() == 20000, "unset keeps the deepest", saved.size(), 1);

    set_every("0");
    saved = strata::core::session_checkpoints_to_save(chain);
    check(saved.size() == 1, "0 keeps the deepest alone", saved.size(), 1);

    set_every("2048");
    saved = strata::core::session_checkpoints_to_save(chain);
    auto d = depths_of(saved);
    check(!d.empty(), "N keeps more than one", d.size(), 2);
    check(contains(d, 20000), "the deepest is always kept", d.size(), d.size());
    check(spaced(d, 2048), "kept checkpoints are at least N apart", d.size(), d.size());
    check(sorted(d), "kept checkpoints keep the chain's order", d.size(), d.size());
    check(d.size() <= 8, "the list is capped", d.size(), 8);

    set_every("100");
    saved = strata::core::session_checkpoints_to_save(chain);
    d = depths_of(saved);
    check(d.size() == 5, "a tight spacing keeps every distinct depth", d.size(), 5);
    check(spaced(d, 100), "spacing holds at 100", d.size(), d.size());

    // A pinned chain: only pinned checkpoints count (the file's resume point is the deepest pinned one).
    const auto pinned = chain_of(depths, true);
    set_every("2048");
    saved = strata::core::session_checkpoints_to_save(pinned);
    d = depths_of(saved);
    check(d.size() == 1 && d[0] == 20000, "a pinned chain keeps the pinned deepest", d.size(), 1);

    // A dense chain: the cap holds, not the spacing.
    {
        std::vector<size_t> dense;
        for (size_t i = 0; i < 12; ++i) dense.push_back(1000 + 500 * i);
        const auto dense_chain = chain_of(dense);
        set_every("1");
        const auto cap = strata::core::session_checkpoints_to_save(dense_chain);
        check(cap.size() == 8, "a chain denser than the cap keeps exactly 8", cap.size(), 8);
        const auto cd = depths_of(cap);
        check(contains(cd, (int64_t) dense.back()), "the cap still keeps the deepest", cd.size(), cd.size());
        check(sorted(cd), "the capped list stays in the chain's order", cd.size(), cd.size());
    }

    // The save path (with its RAM admission) keeps the same set as the plain picker for the same chain.
    const auto expected = depths_of(strata::core::session_checkpoints_to_save(chain));
    const ConversationCheckpoint* deepest = strata::core::session_deepest_checkpoint(chain);
    const uint64_t deepest_only_peak = strata::core::session_save_peak_bytes(deepest, live_for_peak());
    std::vector<ConversationCheckpoint> out;
    std::string why;
    strata::core::SessionSaveLive live = live_for_peak();
    uint64_t asked = 0;
    const bool ok = strata::core::session_save_checkpoints(chain, live,
        [&](uint64_t need, std::string&) { asked = need; return true; }, out, why);
    check(ok, "session_save_checkpoints succeeds", 0, 0);
    check(depths_of(out) == expected, "the save path keeps the same set", out.size(), expected.size());
    check(asked > deepest_only_peak, "the admission counts every checkpoint kept", (size_t) asked, (size_t) deepest_only_peak);
    // the exact number, summed independently: an undercount over-commits the host, a double count refuses saves that fit
    const uint64_t exact = exact_peak(out, live);
    check(asked == exact, "the admission counts every kept checkpoint exactly once", (size_t) asked, (size_t) exact);

    // A refusal with the knob on: the same exact number is asked, nothing is copied, the chain stays untouched.
    {
        std::vector<std::vector<int32_t>> ids_before;
        for (const auto& c : chain) ids_before.push_back(c.ids);
        std::vector<ConversationCheckpoint> refused(1);
        uint64_t asked_refused = 0;
        const std::string refused_why = "low RAM";
        const auto no = [&](uint64_t need, std::string& w) { asked_refused = need; w = refused_why; return false; };
        const bool rejected = strata::core::session_save_checkpoints(chain, live, no, refused, why);
        check(!rejected && why == "low RAM", "a spaced save can refuse", (size_t) rejected, 0);
        check(refused.empty(), "a refusal copies nothing", refused.size(), 0);
        check(asked_refused == exact, "the refusal is asked for the same exact peak", (size_t) asked_refused, (size_t) exact);
        bool chain_intact = ids_before.size() == chain.size();
        for (size_t i = 0; chain_intact && i < chain.size(); ++i) chain_intact = ids_before[i] == chain[i].ids;
        check(chain_intact, "a refusal leaves the live chain untouched", (size_t) chain.size(), depths.size());
    }

    // Knob-off parity: the picker and the save path agree with the deepest-only peak, byte for byte as before.
    set_every(nullptr);
    {
        uint64_t asked_default = 0;
        std::vector<ConversationCheckpoint> out_default;
        const auto yes = [&](uint64_t need, std::string&) { asked_default = need; return true; };
        const bool ok_default = strata::core::session_save_checkpoints(chain, live, yes, out_default, why);
        check(ok_default && out_default.size() == 1 && out_default[0].ids == chain.back().ids,
              "knob off: the deepest alone is copied", out_default.size(), 1);
        check(asked_default == deepest_only_peak, "knob off: the preflight is the old deepest-only peak",
              (size_t) asked_default, (size_t) deepest_only_peak);
    }

    std::printf("session_checkpoints_spacing_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
