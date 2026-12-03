// include/strata/program/marginal_gate.hpp - E06's marginal rule for the pipelined batch's proposals, learned online.
//
// E06 measured what one proposal row of a pipelined group window costs (receipt E06-20261130T034001Z, replay audit
// D over 75,401 recorded slot-windows): inside the windows of one active-slot count, one more row per slot costs
// measured ms (5.274 fitted, 4.483 between the end buckets) and the window makes measured accepted tokens per ms
// (0.0696 at the C8 operating point). Both together give the acceptance a proposal needs to pay for itself, the
// break-even q* = the row's ms x its window's tokens per ms (measured 0.3671), and its rule - a slot's proposals
// ride while its own realized proposal share beats the break-even of the window the row joins - re-decided the
// recorded ADMIT gate's drafted-off windows 27,986 times in favour of drafting, stopped only 25 of the 44,198
// drafted ones, and predicted +10.466% against the independently recomputed measured 11.133% no-latch ceiling.
// That rule lived in the offline replay; this header is its online arithmetic:
//
//   the price side is an EMA pair of window times per number of active slots: windows where the slot carried only
//   its token against windows where it carried a proposal (the windows of one occupancy average each other's
//   rows out, the way E06's fixed-occupancy regression did), their difference being one row's ms;
//   the value side is per slot: the share of its proposals kept (EMA, seeded whole), and the accepted tokens its
//   windows made per ms (EMA; 0 until its first timed window, then the bucket's rate is used).
//
// The decision keeps the shape STRATA_PIPED_MTP_ADAPT runs and SGLang's adaptive parameters publish (E06 anchor
// 3001be726d8090a4d499): a priced-out slot sends windows without proposals but keeps its drafter chain running
// (its K/V stays whole, so nothing is owed when it resumes), and sends proposals again on one probe window every
// `probe` windows - a price is a hypothesis re-tested, never a latch. While the price or the rate side is
// unmeasured the rule never gates, so a fresh engine drafts exactly as it always did. Proposal pricing does not intentionally change the verifier; floating-point schedule changes
// can change near-tie greedy picks. Enable only on a validated configuration.
#pragma once

namespace strata::program::marginal_gate {

/// The EMA of `sample` into `cur` with weight `w`; the first sample is the value itself (`n` counts the samples
/// taken so far, so nothing is biased by a zero start).
inline double ema(double cur, double n, double sample, double w) {
    return n > 0.0 ? (1.0 - w) * cur + w * sample : sample;
}

/// The rule's two measured sides, online, for one number of active slots inside a --batch.
struct Bucket {
    static constexpr double kMinSamples = 8.0;   ///< windows each side must see before a row is priced
    static constexpr double kW = 0.10;           ///< the window EMAs follow the last ~10 windows

    double ms_lo = 0.0, ms_hi = 0.0, n_lo = 0.0, n_hi = 0.0;   ///< window ms with the slot's proposals cut / riding
    double rate = 0.0, rate_n = 0.0;             ///< accepted tokens per ms of the windows without proposals

    /// One judged window at this occupancy: `ms` the slot's time since its last verdict, `rows` the rows its
    /// window carried (1: no proposal rode), `committed` the tokens the window committed (its own included).
    void window(double ms, int rows, int committed) {
        if (ms <= 0.0) return;
        if (rows <= 1) {
            ms_lo = ema(ms_lo, n_lo, ms, kW); n_lo += 1.0;
            rate = ema(rate, rate_n, (double) committed / ms, kW); rate_n += 1.0;
        } else {
            ms_hi = ema(ms_hi, n_hi, ms, kW); n_hi += 1.0;
        }
    }

    /// The ms one more proposal row costs one slot in this bucket: the paired difference of the window times.
    /// <= 0: unmeasured, or the proposing windows measure no slower than the proposing-free ones (the row is
    /// free): either way the rule must not gate.
    double row_ms() const {
        if (n_lo < kMinSamples || n_hi < kMinSamples) return -1.0;
        const double d = ms_hi - ms_lo;
        return d > 0.0 ? d : -1.0;
    }

    /// The accepted tokens per ms this bucket's windows without proposals make: the average a marginal proposal
    /// token must beat. <= 0: unmeasured.
    double tokens_per_ms() const { return rate_n >= kMinSamples && rate > 0.0 ? rate : -1.0; }
};

/// E06's rule: the slot's proposals ride while the accepted tokens per ms its extra row is expected to make
/// (`q`, its realized proposal share, over `row_ms`) beat the accepted tokens per ms of the window the row joins
/// (`tokens_per_ms`). Either side <= 0 (unmeasured): always true - the rule never gates on what it could not
/// measure, and a row measured free is always worth taking.
inline bool drafts(double q, double row_ms, double tokens_per_ms) {
    return row_ms <= 0.0 || tokens_per_ms <= 0.0 || q / row_ms > tokens_per_ms;
}

/// The probe schedule ADAPT runs: a priced-out slot skips windows (counting into `skip`) and rides with
/// proposals on the window where the count reaches `probe`, which resets it - a stale price is re-tested.
/// True: this window is the probe (its proposals ride); false: it goes without (the caller zeroes them).
inline bool probe_due(int& skip, int probe) {
    if (++skip < (probe > 1 ? probe : 1)) return false;
    skip = 0;
    return true;
}

}   // namespace strata::program::marginal_gate
