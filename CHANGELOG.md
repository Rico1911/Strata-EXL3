# Changelog

## v0.2.3 - 2026-12-03 - session and state correctness (source only)

### Fixes
- Gate solo speculative pipeline windows off by default: their undo does not restore all QSA and PLE state. Explicit opt-in remains experimental; batch per-slot execution is unchanged.
- Synchronize GDN snapshot capture before commit/undo and keep terminal MTP draft cells current.
- Continue Windows HIP pin-by-need past alias-rejected ranges without using those ranges; retain driver-refusal handling.
- Handle vanished cache donors as misses and use only a mountable checkpoint for live-fork borrowing.

### Features
- Opt-in STRATA_SESSION_CKPT_EVERY retains spaced checkpoints (maximum eight), with exact RAM admission and allocation-free selection.
- Opt-in STRATA_SESSION_PARTIAL=1 reads session-file prefixes and enables live-fork matching; full-file fallback retained.

### Improvements
- Model-free regression coverage for checkpoint spacing, reclaim, partial reads and fork matching. Local fork regression: 28/28 checks passed before the final source packaging.

### Limitations
- Host-persistence and component evidence only; no native combined-runtime certification or end-to-end speed claim. Partial reads and spaced checkpoints remain opt-in. Partial reads are text-only, retain regular-file and single-link checks and validate header/end marker but do not verify the full-payload checksum; use the default whole-file reader for full integrity verification. The solo pipeline full-footprint undo and warm/cold restore parity remain open. No natural pin alias rejection in four native lab boots; deterministic component evidence only. No binaries or model weights.

## v0.2.2 - 2026-12-03 - scoped inference improvements (source only)

### Fixes
- No standalone defect fix in this delta; existing v0.2.1 guards are retained.

### Features
- Opt-in marginal proposal admission for pipelined MTP (STRATA_PIPED_MTP_MARGINAL=1). Restrict enablement to the tested C6 geometry; default remains off.
- Model-free PLE parity and marginal admission regression tests.

### Improvements
- Host NG6/PLE decode removes redundant integer modulo operations on the verified domain, with scalar oracle fallback and STRATA_PLE_DECODE_HOIST=0 override. Lab host component: 21.30 to 12.07 us per 16-row-token (-43.3%); no measured end-to-end speedup. Local release-worktree MSVC parity: 107,776 cases, zero mismatches.
- RDNA4 WMMA prefill skips fully unused 16-row LDS fragments while preserving partially-live zero-fill. Lab: 104/104 token streams and 13/13 state hashes identical; end-to-end performance within noise.
- MTP admission lab C6 matched pairs: +4.8% / +8.6% simulated-request decode throughput. Teacher-forced KL mean 0.0007 nats, max 0.030; one schedule-sensitive near-tie greedy token flip, not bit-exact. No universal decode speed or quality claim.

### Limitations
- Measurements belong to separate accepted lab snapshots; exact combined release native runtime is not certified. Solo pipelined GDN restore and partial NVMe restore remain outside this delta. No binary or model weights.

## v0.2.1 - 2026-12-02 - heterogeneous source release

### Fixes
- Preserve the preceding mapped codebook validation and regression test.
- Guard shared-mapping ownership and collisions, EP diagnostic thread lifetime and ring bounds, empty expert allocation ranges, teacher-forcing logit bounds and malformed prefill row ranges.

### Features
- Opt-in native HIP/CUDA hybrid layer split and stage-local expert parallelism, with a separate native CUDA worker and disjoint expert ownership.
- Reuse the existing Strata prefill loans and native CUDA GEMM path for wide expert groups; preserve original EXL3 weights, MTP, NG6/PLE and INT8 KV.
### Improvements
- Avoid duplicate cold-expert RAM copies (measured -5.23 GiB for the resident expert complement in the lab configuration).
- Fresh 32K-128K prefill: +4.4% to +5.3% over the matched EXL3 dual baseline in the Cand54 ladder. Earlier Cand49 C6 aggregate +9.2%, steady decode about +0.8%. Separate workloads and versions; see [measurement data](bench/windows-hybrid/README.md).
### Limitations
- Experimental transfer/grouped CUDA changes, additional working-set trim, AMD E17d and CPU PLE-hoist are not shipped here. Long-context quality and exact release-native validation remain open. No binary or model weights.

## v0.1.0-alpha.1 — proposed source prerelease

Windows-first curated EXL3 basis; no model weights, installer or hardware-certified binary.

### Correctness and reliability
- Reject mismatched mapped expert planes and audit every routed expert role against the canonical layout.
- Bound and validate the NG6 safetensors header; reject missing, malformed or wrong-rate required tensors.
- Check every CUDA operation in the PLE IQ4_NL dequant regression and release buffers on error.
- Add four synthetic model-free manifest regressions to Windows and Linux host CI.

### Performance and portability
- Reconstruct a shared indexer tensor once rather than once per role; retain byte-parity validation.
- CUDA gate/up prefill: single K pass; lab component measurement -1.66% kernel span with bit-identical tested output. Not an end-to-end speed claim.
- Compile-compatible CUDA fused decode arm; opt-in grouped fused decode remains off by default.

### Research status (not shipped in this basis)
- Native mixed HIP/CUDA three-owner EXL3 expert execution works in bounded C1 lab tests; all 24,576 expert pairs have unique owners.
- Latest matched lab C1 decode: approximately +9% vs two R9700s (two alternating pairs, token parity passed); prefill remains slower. No C6 EP or simultaneous full-context acceptance.
- C6 primary, C7 conditional, 262,144 configured context per slot; actual occupied context must be reported separately.
- Hardware-validated native Windows binaries are future releases, not implied by host or compile-only CI.

### Release engineering
- Protected main, curated source PR, portable build recipe and manual release workflows.
- Source alpha releases are drafts until reviewed and explicitly published.
- Windows SDK compile candidates are not GPU-tested releases.
