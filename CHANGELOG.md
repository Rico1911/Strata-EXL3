# Changelog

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
