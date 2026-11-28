"""tools/exl3_placement.py - how a routing trace's rows fall on the devices of a placement (EXL3 three-GPU study).

Reads a `--dump-routing` trace (records: int32 layer, int32 k, k int32 ids, k float32 weights) and the expert profile
(`STRP`, ranked (layer, expert) pairs), then places the pairs the way `generate.cpp` does today - the AMD stage caches
take the profile's first pairs of their own layers, the CUDA tier the next ranked pairs neither holds - or by a
frequency-ranked map built from a TRAINING trace, and reports for a HELD-OUT trace the routed rows each device would
compute (AMD0, AMD1, NVIDIA, host).  The placement only moves where an expert runs; ids and weights are untouched.

    python tools/exl3_placement.py --profile P --train T1 --test T2 [--split 25] [--amd0 N] [--amd1 N] [--cuda N]
            [--out map.json]
"""
import argparse, json, struct
from collections import Counter
from pathlib import Path

N_LAYER, N_EXPERT = 48, 512


def read_profile(path):
    blob = Path(path).read_bytes()
    assert blob[:4] == b"STRP", path
    ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
    return [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]


def read_trace(path):
    blob = Path(path).read_bytes()
    off, cnt, rows = 0, Counter(), 0
    while off + 8 <= len(blob):
        l, k = struct.unpack_from("<ii", blob, off)
        off += 8
        ids = struct.unpack_from(f"<{k}i", blob, off)
        off += 8 * k   # ids, then weights
        for e in ids:
            cnt[(l, e)] += 1
        rows += k
    return cnt, rows


def place(order, split, amd, cuda):
    """amd[s]: slots of stage s (layers [0, split) / [split, 48)); cuda: tier slots - in `order`'s ranking"""
    dev, used = {}, [0, 0, 0]
    for l, e in order:
        s = 0 if l < split else 1
        if used[s] < amd[s]:
            dev[(l, e)] = s; used[s] += 1
    for l, e in order:
        if (l, e) in dev:
            continue
        if used[2] < cuda:
            dev[(l, e)] = 2; used[2] += 1
    return dev


def report(name, dev, test, rows):
    by = Counter()
    for pair, c in test.items():
        by[dev.get(pair, 3)] += c
    names = ["AMD0", "AMD1", "NVIDIA", "host"]
    print(f"{name}: " + ", ".join(f"{names[d]} {100.0 * by[d] / rows:.1f}%" for d in range(4)))
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--split", type=int, default=25)
    ap.add_argument("--amd0", type=int, default=9800)
    ap.add_argument("--amd1", type=int, default=9800)
    ap.add_argument("--cuda", type=int, default=2900)
    ap.add_argument("--out")
    ap.add_argument("--emit-cuda-map", help="write the cost-aware NVIDIA order (STRATA_EXL3_CUDA_MAP)")
    ap.add_argument("--chunk", type=int, default=6144, help="prompt chunk tokens")
    ap.add_argument("--stage-weight", default="1,1", help="critical-path weight of stage 0,1")
    a = ap.parse_args()
    train, test, rows = Counter(), Counter(), 0
    for t in a.train:
        c, _ = read_trace(t); train.update(c)
    for t in a.test:
        c, r = read_trace(t); test.update(c); rows += r
    prof = read_profile(a.profile)
    amd = [a.amd0, a.amd1]
    print(f"test rows {rows}, distinct pairs {len(test)}; slots AMD0 {a.amd0}, AMD1 {a.amd1}, NVIDIA {a.cuda}")
    report("profile order (today)", place(prof, a.split, amd, a.cuda), test, rows)
    rank = sorted(((l, e) for l in range(N_LAYER) for e in range(N_EXPERT)),
                  key=lambda p: (-train.get(p, 0), prof.index(p) if p in train else 0))
    freq = place(rank, a.split, amd, a.cuda)
    report("train-frequency order", freq, test, rows)
    if a.emit_cuda_map:
        # cost-aware NVIDIA set for the prompt path: an expert the AMD stage does not hold costs that stage one blob
        # stream per chunk that touches it; on the card it costs the stage nothing it waits for (measured P6).  Value =
        # P(a chunk of `chunk` tokens touches it) x the stage's weight (its share of the critical path).  Decode
        # gets no weight: the card's decode path measured slower than the CPU fallback (C8 -28%).
        tok = max(1, sum(train.values()) // 10 // N_LAYER)            # tokens in the training traces
        wst = [float(x) for x in a.stage_weight.split(',')]
        amd_dev = place(prof, a.split, amd, 0)
        import math
        cand = []
        for l in range(N_LAYER):
            s = 0 if l < a.split else 1
            for e in range(N_EXPERT):
                if (l, e) in amd_dev: continue
                rate = (train.get((l, e), 0) + 0.5) / tok               # routes a token (smoothed)
                p = 1.0 - math.exp(-rate * a.chunk)
                cand.append((wst[s] * p, l, e, s, p))
        cand.sort(reverse=True)
        chosen = cand[:a.cuda]
        left = cand[a.cuda:]
        for s in (0, 1):
            print(f"stage {s}: NVIDIA takes {sum(1 for c in chosen if c[3] == s)} experts; expected streamed per chunk "
                  f"{sum(c[4] for c in left if c[3] == s):.0f} (of {sum(c[4] for c in cand if c[3] == s):.0f} without the card)")
        with open(a.emit_cuda_map, 'w') as f:
            for c in chosen: f.write(f"{c[1]} {c[2]}\n")
        print(f"wrote {len(chosen)} pairs to {a.emit_cuda_map}")
    if a.out:
        Path(a.out).write_text(json.dumps({"version": 1, "split": a.split, "slots": {"amd0": a.amd0, "amd1": a.amd1, "cuda": a.cuda},
                                           "device": {f"{l}:{e}": d for (l, e), d in freq.items()}}))


if __name__ == "__main__":
    main()
