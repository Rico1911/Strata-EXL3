// The standard headers are at the top of conversation_file.cpp (this file is included inside namespace strata::core).
//
// Ported from Strata PR #7656, head b1ce2a4c8bb2f28b24c9c206f57948e046f9e0a4 (MIT,
// Niko1221/Strata).
// Local adaptations, all in the refusing direction (a file the engine's whole-file reader would not parse is refused
// here too; nothing accepts more bytes or allocates more memory than the whole-file read would):
//  - the switch check shares one env reader with the cache's fork matching (conversation_fork_matches_enabled,
//    conversation_cache.hpp) and reads the env per call, like STRATA_SESSION_CKPT_EVERY does, so a test can flip it;
//  - the same SessionReadLimits the whole-file read enforces are enforced here: max_file_bytes, the minimum size,
//    geometry (upstream), layer_range, max_tokens per id/image count, max_checkpoints, max_kv_layers, max_state_bytes
//    BEFORE an array is allocated (upstream checked it after the read), and max_kv_bytes per K/V part;
//  - the walker and the truncated part sizes refuse rather than wrap on absurd file counts (skip_pair bounds the
//    count by what the file could hold; the per-cell multiply is checked before it is used);
//  - the knob-off refusal message names its actual cause.
// Everything else is the upstream module: v1 only, read-only, STRATA_SESSION_PARTIAL gated; unset, the whole-file
// read is what runs, byte for byte.

bool session_partial_enabled() {
    return conversation_fork_matches_enabled();
}

int64_t session_partial_page_align(int64_t d, int64_t page) {
    if (d <= 0) return 0;
    const int64_t p = page > 0 ? page : 1;
    return (d / p) * p;
}

int64_t session_partial_lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return (int64_t) i;
}

PartialPick session_partial_pick(const std::vector<std::vector<int32_t>>& ck_ids,
                                 const std::vector<int32_t>& prompt, int64_t page, int64_t floor_tokens) {
    // Two rules, the first that applies wins:
    //   1. the deepest checkpoint no deeper than the common prefix: its ids ARE a prefix of the prompt (the exact
    //      case the whole read was built for), so nothing read here is wasted and the engine prefills from its depth;
    //   2. otherwise (a fork or a rewritten turn) every checkpoint is deeper than the common prefix: mount the one
    //      with the longest common prefix, and the engine rewinds the state to that prefix and refills the tail (a
    //      parked live state already rewinds).  Both need lcp >= floor_tokens: a shallow mount is not worth a restore.
    PartialPick prefix, partial;
    int64_t prefix_depth = -1, partial_lcp = -1;
    for (size_t i = 0; i < ck_ids.size(); ++i) {
        const auto& ids = ck_ids[i];
        if (ids.empty()) continue;
        const int64_t lcp = session_partial_lcp(ids, prompt);
        if (lcp < floor_tokens) continue;
        const int64_t usable = session_partial_page_align(lcp, page);
        if (usable <= 0) continue;
        const int64_t depth = (int64_t) ids.size();
        // "is a prefix" is decided on the raw LCP: the checkpoint depth need not be page aligned (alignment is for the
        // read sizes and the tail count only)
        if (depth <= lcp) {
            if (depth > prefix_depth) {
                prefix_depth = depth;
                prefix.index = (int64_t) i;
                prefix.depth = depth;
                prefix.lcp = usable;
                prefix.exact = true;
            }
        } else if (usable > partial_lcp || (usable == partial_lcp && depth < partial.depth)) {
            // the same common prefix from several checkpoints: take the SHALLOWEST, fewer bytes read (the engine
            // refills whatever the depth left over)
            partial_lcp = usable;
            partial.index = (int64_t) i;
            partial.depth = depth;
            partial.lcp = usable;
            partial.exact = false;
        }
    }
    PartialPick best = prefix.index >= 0 ? prefix : partial;
    if (best.index < 0)
        best.why = "no checkpoint shares " + std::to_string(floor_tokens) + " tokens with the prompt";
    return best;
}

namespace {

struct Rd {
    RawFile f;
    uint64_t size = 0;
    std::string err;
    bool open(const std::string& path) {
        // Use the full reader's no-follow, regular-file, single-link checks on the actual handle.
        if (!f.open_session(path, size, true)) { err = f.error(); return false; }
        return true;
    }
    bool at(uint64_t off, void* p, size_t n) {
        if (off > size || n > size - off) { err = "read past the end"; return false; }
        if (n && !f.read_at(off, static_cast<uint8_t*>(p), n)) { err = f.error(); return false; }
        return true;
    }
};

constexpr uint64_t kV1Header = 64;
constexpr char kV1Magic[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x01'};

struct Walk {
    Rd& rd;
    uint64_t off = 0;
    bool u64(uint64_t& v) { return rd.at(off, &v, 8) && (off += 8, true); }
    bool i64(int64_t& v) { return rd.at(off, &v, 8) && (off += 8, true); }
    bool buf(uint64_t& body_off, uint64_t& len) {
        if (!u64(len)) return false;
        if (off > rd.size || len > rd.size - off) return false;
        body_off = off;
        off += len;
        return true;
    }
    bool skip_pair(uint64_t count, uint64_t elem) {
        // refuse rather than wrap: the count comes from the file, and count * elem must never be computed unchecked
        if (elem == 0 || count > (rd.size - off) / elem) return false;
        off += count * elem;
        return true;
    }
};

struct CkRef {
    uint64_t ids_off = 0, ids_len = 0;
    uint64_t imgs_len = 0;   // (local: so the caller can bound it by limits.max_tokens like the whole-file reader)
    uint64_t state_off[5] = {0, 0, 0, 0, 0};
    uint64_t state_len[5] = {0, 0, 0, 0, 0};
    uint64_t used = 0;
};

struct V1Header {
    uint64_t model = 0, config = 0, payload = 0;
};

bool parse_v1_header(Rd& rd, const SessionFileIdentity& id, V1Header& h, std::string& error) {
    uint8_t hb[kV1Header];
    if (!rd.at(0, hb, kV1Header)) { error = "session file: header read error: " + rd.err; return false; }
    if (std::memcmp(hb, kV1Magic, 8) != 0) { error = "session file: not a v1 session file (magic)"; return false; }
    uint32_t version = 0, hsize = 0;
    uint64_t r0 = 0, r1 = 0, hh = 0;
    std::memcpy(&version, hb + 8, 4);
    std::memcpy(&hsize, hb + 12, 4);
    std::memcpy(&h.model, hb + 16, 8);
    std::memcpy(&h.config, hb + 24, 8);
    std::memcpy(&h.payload, hb + 32, 8);
    std::memcpy(&r0, hb + 40, 8);
    std::memcpy(&r1, hb + 48, 8);
    std::memcpy(&hh, hb + 56, 8);
    if (hh != session_hash64(hb, 56, 0)) { error = "session file: header checksum mismatch"; return false; }
    if (version != 1 || hsize != kV1Header || r0 || r1) { error = "session file: invalid header fields"; return false; }
    if (h.model != id.model) { error = "session file: saved with another model (model fingerprint differs)"; return false; }
    if (h.config != id.config) {
        error = "session file: saved with another engine configuration (config fingerprint differs)";
        return false;
    }
    if (rd.size < kV1Header + kTrailer || rd.size - kV1Header - kTrailer != h.payload) {
        error = "session file: size " + std::to_string(rd.size) + " does not match the header";
        return false;
    }
    char end[8];
    if (!rd.at(rd.size - sizeof(end), end, sizeof(end)) || std::memcmp(end, kEnd, sizeof(end)) != 0) {
        error = "session file: bad end marker";
        return false;
    }
    return true;
}

// v1 writes a vec<T> as an element COUNT: ids are int32 counts, imgs are (i64,u64) pair counts, state is bytes.
bool walk_ck(Walk& w, CkRef& c, std::string& error) {
    if (!w.u64(c.ids_len) || !w.skip_pair(c.ids_len, 4)) { error = "session file: checkpoint ids truncated"; return false; }
    c.ids_off = w.off - c.ids_len * 4;
    if (!w.u64(c.imgs_len) || !w.skip_pair(c.imgs_len, 16)) { error = "session file: checkpoint images truncated"; return false; }
    for (int p = 0; p < 5; ++p)
        if (!w.buf(c.state_off[p], c.state_len[p])) { error = "session file: checkpoint state truncated"; return false; }
    if (!w.u64(c.used)) { error = "session file: checkpoint used truncated"; return false; }
    return true;
}

struct KvLayer {
    int64_t format = 0, cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    uint64_t part_off[5] = {0, 0, 0, 0, 0};
    uint64_t part_len[5] = {0, 0, 0, 0, 0};
};

}   // namespace

bool session_partial_v1_info(const std::string& path, const SessionFileIdentity& id, V1PartialInfo& out,
                             std::string& error) {
    Rd rd;
    if (!rd.open(path)) { error = "session file: " + rd.err; return false; }
    if (rd.size < kV1Header + 16) { error = "session file: size " + std::to_string(rd.size) + " is below the minimum"; return false; }
    V1Header h;
    if (!parse_v1_header(rd, id, h, error)) return false;
    Walk w{rd, kV1Header};
    for (int i = 0; i < 18; ++i) { int64_t v = 0; if (!w.i64(v)) { error = "session file: geometry truncated"; return false; } }
    int64_t lo = 0, hi = 0;
    uint64_t cvec = 0;
    if (!w.i64(lo) || !w.i64(hi) || !w.u64(cvec)) { error = "session file: carve truncated"; return false; }
    CkRef live;
    if (!walk_ck(w, live, error)) return false;
    out.live_tokens = (int64_t) live.ids_len;
    uint64_t n = 0;
    if (!w.u64(n) || n > 256) { error = "session file: too many checkpoints"; return false; }
    out.ckpt_depths.clear();
    for (uint64_t i = 0; i < n; ++i) {
        CkRef c;
        if (!walk_ck(w, c, error)) return false;
        out.ckpt_depths.push_back((int64_t) c.ids_len);
    }
    uint64_t layers = 0;
    if (!w.u64(layers) || layers > 4096) { error = "session file: invalid k/v layer count"; return false; }
    out.layers = (int64_t) layers;
    return true;
}

bool session_partial_read_prefix_v1(const std::string& path, const SessionFileIdentity& id,
                                    const std::vector<int32_t>& prompt, SavedConversation& image, size_t& bytes,
                                    std::string& error, const SessionReadLimits& limits,
                                    const std::function<bool(uint64_t, std::string&)>& fits, SessionStatus* status,
                                    bool* live_would_match, PartialPick* pick_out) {
    SessionStatus st;
    st.error = SessionError::invalid;
    auto fail = [&](const std::string& m, SessionError k = SessionError::invalid) {
        error = m;
        st.error = k;
        if (status) *status = st;
        return false;
    };
    if (!session_partial_enabled()) return fail("session file: the partial read needs STRATA_SESSION_PARTIAL=1");
    if (live_would_match) *live_would_match = false;

    Rd rd;
    if (!rd.open(path)) return fail("session file: " + rd.err, SessionError::io);
    if (rd.size < kV1Header + 16)
        return fail("session file: size " + std::to_string(rd.size) + " is below the minimum");
    const uint64_t max_size = session_read_max_file_bytes(limits);
    if (rd.size > max_size || rd.size > (uint64_t) std::numeric_limits<size_t>::max())
        return fail("session file: size " + std::to_string(rd.size) + " exceeds this engine's limit" +
                    (max_size == UINT64_MAX ? std::string() : " of " + std::to_string(max_size)));
    V1Header h;
    if (!parse_v1_header(rd, id, h, error)) return fail(error);

    Walk w{rd, kV1Header};
    SavedConversation out;
    for (auto& g : out.geometry) {
        int64_t v = 0;
        if (!w.i64(v)) return fail("session file: geometry truncated");
        g = v;
    }
    if (limits.geometry && *limits.geometry != out.geometry)
        return fail("session file: saved with another model geometry than this runtime's");
    uint64_t cvec = 0;
    if (!w.i64(out.layer_lo) || !w.i64(out.layer_hi) || !w.u64(cvec)) return fail("session file: carve truncated");
    // checked before any state array is read: a file of another range allocates nothing (as in the whole-file read)
    if (limits.layer_range &&
        (limits.layer_range->first != out.layer_lo || limits.layer_range->second != out.layer_hi))
        return fail("session file: saved with another layer range than this runtime's");
    if (cvec > 1) return fail("session file: invalid cvec flag");
    out.cvec = cvec == 1;

    CkRef live_ref;
    if (!walk_ck(w, live_ref, error)) return fail(error);
    if (live_ref.imgs_len != 0) return fail("session file: partial read requires text-only state");
    if (live_ref.ids_len > limits.max_tokens || live_ref.imgs_len > limits.max_tokens)
        return fail("session file: token or image count exceeds this engine's limit");
    const int64_t live_tokens = (int64_t) live_ref.ids_len;

    std::vector<CkRef> cks;
    {
        uint64_t n = 0;
        if (!w.u64(n) || n > 256 || n > limits.max_checkpoints) return fail("session file: invalid checkpoint count");
        cks.resize((size_t) n);
        for (auto& c : cks) {
            if (!walk_ck(w, c, error)) return fail(error);
            if (c.imgs_len != 0) return fail("session file: partial read requires text-only state");
            if (c.ids_len > limits.max_tokens || c.imgs_len > limits.max_tokens)
                return fail("session file: token or image count exceeds this engine's limit");
        }
    }
    uint64_t n_layers = 0;
    if (!w.u64(n_layers) || n_layers > 4096 || n_layers > limits.max_kv_layers)
        return fail("session file: invalid K/V layer count");
    std::vector<KvLayer> layers((size_t) n_layers);
    for (auto& l : layers) {
        int64_t fmt = 0;
        if (!w.i64(fmt) || !w.i64(l.cells) || !w.i64(l.heads) || !w.i64(l.head_dim) || !w.i64(l.page_size) ||
            !w.i64(l.pooled_rows) || !w.i64(l.idx_dim))
            return fail("session file: K/V layer header truncated");
        if (fmt < INT32_MIN || fmt > INT32_MAX) return fail("session file: invalid K/V format");
        l.format = (int) fmt;
        for (int p = 0; p < 5; ++p)
            if (!w.buf(l.part_off[p], l.part_len[p])) return fail("session file: K/V part truncated");
    }

    if (w.off != rd.size - kTrailer) return fail("session file: payload size mismatch");
    uint64_t id_bytes = sat_mul(live_ref.ids_len, sizeof(int32_t));
    for (const auto& c : cks) id_bytes = sat_add(id_bytes, sat_mul(c.ids_len, sizeof(int32_t)));
    const uint64_t meta_bytes = sat_add(id_bytes, uint64_t(1) << 20);
    if (fits) {
        std::string why;
        if (!fits(meta_bytes, why)) return fail("session file: " + why, SessionError::storage);
    }

    // The live state takes part in the pick: its ids are the archive's longest "checkpoint".
    std::vector<std::vector<int32_t>> ck_ids;
    ck_ids.reserve(cks.size() + 1);
    int64_t page = layers.empty() ? 1 : (layers[0].page_size > 0 ? layers[0].page_size : 1);
    // live goes first (deepest, the likeliest pick), the checkpoints follow in file order
    {
        std::vector<int32_t> ids((size_t) live_tokens);
        if (live_tokens && !rd.at(live_ref.ids_off, ids.data(), (size_t) live_tokens * 4))
            return fail("session file: live ids read error: " + rd.err, SessionError::io);
        ck_ids.push_back(std::move(ids));
    }
    for (const auto& c : cks) {
        std::vector<int32_t> ids((size_t) c.ids_len);
        if (!ids.empty() && !rd.at(c.ids_off, ids.data(), ids.size() * 4))
            return fail("session file: checkpoint ids read error: " + rd.err, SessionError::io);
        ck_ids.push_back(std::move(ids));
    }
    // the live state against the prompt: live_would_match says the whole prompt is already in it
    const int64_t live_lcp = session_partial_lcp(ck_ids[0], prompt);
    if (live_would_match) *live_would_match = live_lcp >= (int64_t) prompt.size() && live_tokens > 0;

    PartialPick pick = session_partial_pick(ck_ids, prompt, page, 1024);
    if (pick.index < 0) return fail("session file: " + pick.why);
    if (pick_out) *pick_out = pick;
    const CkRef& chosen = pick.index == 0 ? live_ref : cks[(size_t) pick.index - 1];
    const int64_t P = pick.depth;

    // the image's bytes before anything is allocated: the checkpoint's fields plus the truncated K/V
    uint64_t planned = sat_add(meta_bytes, sat_mul((uint64_t) P, sizeof(int32_t)));
    for (int p = 0; p < 5; ++p) planned = sat_add(planned, chosen.state_len[p]);
    auto part_sizes = [&](size_t li, uint64_t (&sizes)[5]) -> bool {
        const KvLayer& l = layers[li];
        const uint64_t cells_full = (uint64_t) (l.cells > 0 ? l.cells : 0);
        const uint64_t pg = (uint64_t) (l.page_size > 0 ? l.page_size : 1);
        if (P <= 0 || (uint64_t) P > (uint64_t) INT64_MAX - (pg - 1)) return false;
        const uint64_t cP = ((uint64_t) P + pg - 1) / pg * pg;
        if (l.idx_dim < 0 || (uint64_t) l.idx_dim > UINT64_MAX / 4) return false;
        for (int p = 0; p < 5; ++p) sizes[p] = 0;
        if (cells_full)
            for (int p = 0; p < 4; ++p) {
                const uint64_t per_cell = l.part_len[p] / cells_full;
                if (per_cell && cP > UINT64_MAX / per_cell) return false;   // refuse rather than wrap
                sizes[p] = cP * per_cell;
            }
        const uint64_t row_bytes = (uint64_t) (l.idx_dim > 0 ? l.idx_dim : 0) * 4;
        if (l.part_len[4] && row_bytes) {
            const uint64_t rows_full = l.part_len[4] / row_bytes;
            const uint64_t upto_full = (uint64_t) live_tokens;
            const uint64_t idx_block = rows_full > 1 && upto_full ? upto_full / (rows_full - 1) : 0;
            uint64_t rows_P = idx_block ? (uint64_t) P / idx_block + 1 : rows_full;
            rows_P = std::min<uint64_t>(rows_P, rows_full);
            sizes[4] = rows_P * row_bytes;
        }
        return true;
    };
    for (size_t li = 0; li < layers.size(); ++li) {
        uint64_t sizes[5];
        if (!part_sizes(li, sizes)) return fail("session file: K/V prefix size overflow");
        for (uint64_t n : sizes) planned = sat_add(planned, n);
        for (int p = 0; p < 5; ++p)
            if (sizes[p] > layers[li].part_len[p]) return fail("session file: K/V prefix exceeds its part");
        if (li < limits.max_kv_bytes.size())
            for (int p = 0; p < 5; ++p)
                if (sizes[p] > limits.max_kv_bytes[li][p])
                    return fail("session file: K/V part exceeds this engine's limit");
    }
    if (fits) {
        std::string why;
        if (!fits(planned, why)) return fail("session file: " + why, SessionError::storage);
    }

    // assemble: live = the chosen checkpoint (ids + running state), K/V truncated to P's cells
    out.live = ConversationCheckpoint{};
    out.live.ids.resize((size_t) P);
    if (P && !rd.at(chosen.ids_off, out.live.ids.data(), (size_t) P * 4))
        return fail("session file: checkpoint ids read error: " + rd.err, SessionError::io);
    // Text-only: image-bearing archives were refused before the mount decision.
    std::vector<uint8_t>* state[5] = {&out.live.gdn, &out.live.ple, &out.live.tails, &out.live.dead, &out.live.block_pos};
    for (int p = 0; p < 5; ++p) {
        const uint64_t n = chosen.state_len[p];
        if (!n) continue;
        if (n > limits.max_state_bytes[(size_t) p])      // bound before the allocation (the whole-file read's order)
            return fail("session file: state array exceeds this engine's limit");
        state[p]->resize((size_t) n);
        if (!rd.at(chosen.state_off[p], state[p]->data(), (size_t) n))
            return fail("session file: checkpoint state read error: " + rd.err, SessionError::io);
    }
    out.live.used = chosen.used;

    out.kv.resize((size_t) n_layers);
    uint64_t read_bytes = 0;
    for (size_t li = 0; li < layers.size(); ++li) {
        const KvLayer& l = layers[li];
        ConversationKv& k = out.kv[li];
        k.format = (int) l.format;
        k.heads = l.heads;
        k.head_dim = l.head_dim;
        k.page_size = l.page_size;
        k.idx_dim = l.idx_dim;
        k.cells = (int64_t) ((P + (int64_t) (l.page_size > 0 ? l.page_size : 1) - 1) /
                              (int64_t) (l.page_size > 0 ? l.page_size : 1) *
                              (int64_t) (l.page_size > 0 ? l.page_size : 1));
        uint64_t sizes[5];
        if (!part_sizes(li, sizes)) return fail("session file: K/V prefix size overflow");
        ConversationBuffer* bufs[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
        for (int p = 0; p < 5; ++p) {
            const uint64_t n = sizes[p];
            *bufs[p] = ConversationBuffer{};
            if (!n) continue;
            bufs[p]->resize((size_t) n);
            if (!bufs[p]->visit(0, (size_t) n, [&](uint8_t* q, size_t cn, size_t at) {
                    return rd.at(l.part_off[p] + (uint64_t) at, q, cn);
                }))
                return fail("session file: K/V part read error: " + rd.err, SessionError::io);
            read_bytes += n;
        }
        const uint64_t row_bytes = (uint64_t) (l.idx_dim > 0 ? l.idx_dim : 0) * 4;
        k.pooled_rows = (int64_t) (row_bytes ? sizes[4] / row_bytes : 0);
    }
    // what was read, for the log (the restore line reports the rest)
    std::fprintf(stderr, "strata serve: conversation cache: partial read: depth=%lld lcp=%lld tail=%lld bytes=%llu "
                         "[partial=%d v1=%d]\n",
                 (long long) P, (long long) pick.lcp, (long long) prompt.size() - pick.lcp,
                 (unsigned long long) read_bytes, (int) !pick.exact, 1);
    image = std::move(out);
    bytes = (size_t) read_bytes;
    st.error = SessionError::none;
    if (status) *status = st;
    return true;
}
