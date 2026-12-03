// src/program/marginal_gate_test.cpp - E06's marginal proposal rule, learned online (header-only, CPU).
//
//   1. ema(): the first sample is the value; later ones pull by their weight;
//   2. a cold bucket prices nothing (row_ms and tokens_per_ms stay <= 0 below kMinSamples);
//   3. E06's measured C8 numbers (5.274 ms a row, 0.07 accepted tokens per ms) price the break-even where its
//      audit put it (q* = 0.3671), and drafts() flips exactly there;
//   4. a bucket whose proposing windows measure no slower than the proposing-free ones prices the row free:
//      never gate;
//   5. unmeasured sides never gate; a slot that keeps nothing is priced out once both sides are known;
//   6. probe_due(8): seven skips then a probe, the counter resets; probe 1 never skips.
#include "strata/program/marginal_gate.hpp"

#include <cstdio>

namespace mg = strata::program::marginal_gate;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}

int main() {
    // 1. ema()
    double v = 0.0, n = 0.0;
    v = mg::ema(v, n, 50.0, 0.1); n += 1.0;
    check(v == 50.0, "ema: the first sample is the value itself (no warm-up bias)");
    v = mg::ema(v, n, 100.0, 0.1); n += 1.0;
    check(v > 54.99 && v < 55.01, "ema: the second sample pulls by its weight");

    // 2. a cold bucket prices nothing
    mg::Bucket b;
    for (int i = 0; i < (int) mg::Bucket::kMinSamples - 1; ++i) b.window(50.0, 1, 2);
    for (int i = 0; i < (int) mg::Bucket::kMinSamples - 1; ++i) b.window(56.0, 2, 3);
    check(b.row_ms() < 0.0 && b.tokens_per_ms() < 0.0, "cold bucket: neither side prices (never gate)");

    // 3. E06's measured C8 numbers: a 5.274 ms row against 0.07 accepted tokens per ms -> break-even 0.36919
    mg::Bucket c;
    for (int i = 0; i < 40; ++i) { c.window(100.0, 1, 7); c.window(105.274, 2, 9); }
    check(c.row_ms() > 5.27 && c.row_ms() < 5.28, "the paired window times price the row at their difference");
    const double q_star = c.row_ms() * c.tokens_per_ms();
    check(q_star > 0.369 && q_star < 0.370, "the row's ms times the window's tokens/ms is the break-even share");
    check(!mg::drafts(0.369, 5.274, 0.07), "a share below the break-even is priced out (E06's q* = 0.3671 shape)");
    check(mg::drafts(0.370, 5.274, 0.07), "a share above the break-even rides");

    // 4. a free row is never priced
    mg::Bucket f;
    for (int i = 0; i < 20; ++i) { f.window(50.0, 1, 2); f.window(50.0, 2, 4); }
    check(f.row_ms() < 0.0, "proposing windows no slower than proposing-free: the row is free, never gate");

    // 5. unmeasured sides never gate
    check(mg::drafts(0.0, -1.0, 0.05), "an unmeasured row never gates");
    check(mg::drafts(0.0, 5.0, -1.0), "an unmeasured rate never gates");
    check(!mg::drafts(0.0, 5.0, 0.05), "a slot that keeps nothing is priced out once both sides are known");

    // 6. probe_due
    int skip = 0, probes = 0, skips = 0;
    for (int i = 0; i < 24; ++i) { if (mg::probe_due(skip, 8)) ++probes; else ++skips; }
    check(probes == 3 && skips == 21, "probe 8: every eighth window rides, the counter resets");
    skip = 0; probes = 0;
    for (int i = 0; i < 5; ++i) if (mg::probe_due(skip, 1)) ++probes;
    check(probes == 5, "probe 1 never skips");

    std::printf("%s: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
