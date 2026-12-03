# Strata-EXL3-Windows

**Native Windows research port · experimental alpha · AMD HIP + NVIDIA CUDA**

An independent research fork of [Strata](https://github.com/Niko1221/Strata), bringing native EXL3 inference to discrete consumer GPUs on Windows, including AMD RDNA4 (gfx1201) and mixed AMD/NVIDIA systems. Not an official Strata or ExLlamaV3 release.

## Why EXL3?

We want high model quality **and** practical local inference, rather than optimizing tokens per second at the expense of correctness. In a small, matched evaluation on AMD Strix Halo on November 24–25, 2026, the EXL3 checkpoint performed better than two GGUF configurations:

| Engine / quantization | Correct | Accuracy |
|---|---:|---:|
| Strata / Unsloth UD-IQ4_XS v3.1 | 15/22 | 68.2% |
| Strata / Unsloth UD-Q4_K_XL v3.1 | 15/22 | 68.2% |
| Crucible v0.38.1 / EXL3 4.05 bpw (h6_ng6) | 20/22 | 90.9% |

**+22.7 percentage points** on the matched cases. This is a small cross-engine evaluation, not a controlled quantization-only comparison or proof of universal superiority. IQ3_S is a separate Windows performance baseline; it was not one of the three configurations in this quality comparison. The EXL3 result was obtained with **Crucible on Linux Strix Halo**, not this Windows port.

A separate creative SVG task asked for a capybara balancing on a unicycle while juggling three teapots. Each model produced a rendered result; this is a qualitative illustration, not an extra scored reasoning task.

![Original rendered SVG comparison](bench/exl3-quality/compare-3.png)

[Original matched scores, prompts, methodology and SVG metadata](bench/exl3-quality/README.md)

## Development targets

- Preserve EXL3 checkpoint semantics, including NG6/PLE, sparse MTP and quality.
- Native HIP/ROCm and CUDA kernels, with bounded host/device memory.
- Mixed discrete-GPU execution; initially 2× Radeon AI PRO R9700 (32 GiB each) plus an RTX 3080 Ti (12 GiB).
- Target six concurrent slots (C6), seven after validation, with 262,144 configured context per slot; actual occupied context is tested separately.
- Maximize useful local computation on all three GPUs in prefill and decode. Expert residency is a means, not the goal; minimize host/PCIe transfers of expert weights.
- Measure decode, prefill, peak RAM/VRAM, PCIe traffic, concurrency and correctness separately.
- Prefer small verified improvements, independent code review, and before/after measurements.

## v0.2.3 - session and state correctness

Safer solo speculative-window defaults, snapshot ordering, terminal MTP cache maintenance, Windows HIP pinning and cache-fork handling. Spaced checkpoints (STRATA_SESSION_CKPT_EVERY) and partial session reads (STRATA_SESSION_PARTIAL=1) are opt-in. See [CHANGELOG](CHANGELOG.md) for limitations; no end-to-end speedup or native binary certification is claimed.

## v0.2.2 - scoped source improvements

Host NG6/PLE decode is bit-exact on the tested domain with an oracle fallback; redundant RDNA4 prefill staging is removed. Opt-in marginal MTP admission was measured only in a C6 lab configuration. See [CHANGELOG](CHANGELOG.md) for precise component measurements, the near-tie quality caveat and release limits. No native binary or combined-runtime certification.

## v0.2.1 - experimental mixed-GPU source release

Hybrid layer split plus stage-local expert parallelism now has measured C6 and fresh 32K-128K prefill lab evidence. The two R9700s and CUDA worker compute actual expert work; each routed pair has one designated owner (GPU or host complement). The hybrid mode remains opt-in. Keep STRATA_SPLIT_EP_COLD_INPLACE and STRATA_HETERO_OVERLAP disabled; do not set STRATA_HETERO_STAGED=0. These experimental paths have shown faults or incorrect logits in the lab. Shared mappings are for cooperating local processes, not a security boundary.

**Measured fresh prefill:**

| Fresh prompt | Dual tok/s | Hybrid tok/s | Change | Dual free GiB | Hybrid free GiB |
|---|---:|---:|---:|---:|---:|
| 32K | 2213 | 2324 | +5.0% | 21.4 | 17.0 |
| 64K | 2533 | 2666 | +5.3% | 20.3 | 16.1 |
| 96K | 2633 | 2751 | +4.4% | 19.2 | 15.0 |
| 128K | 2549 | 2678 | +5.1% | 18.0 | 14.2 |

Earlier short-context C6: 112.23 to 122.61 aggregate emitted tok/s (+9.25%); steady decode 167.01 to 168.39 (+0.83%). These are distinct metrics and separate candidate snapshots.

[Sanitized measurement data, scope and limitations](bench/windows-hybrid/README.md). Long-context quality, simultaneous fully populated slots, and public native binaries are not certified. Source candidate only; see [CHANGELOG](CHANGELOG.md), [building](BUILDING-EXL3.md) and [release process](RELEASING.md).


## Where we started / references

Strata 0.2.20 is the upstream public base. The port is based on a locally developed PR20 integration branch, including prior RDNA and HIP work, plus the EXL3 loader and subsequent fixes. The initial public snapshot excludes private history, internal agents, machine-specific launchers, model files and unpublished test logs.

We stand on work by [Strata](https://github.com/Niko1221/Strata), [nasone32's Strata EXL3 fork](https://github.com/nasone32/Strata-EXL3-fork), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Radiance](https://github.com/Dyluhn/radiance-exl3), [Crucible](https://github.com/jaedync/crucible-strix-halo), [RANMA.cpp](https://github.com/saturnsky/ranma.cpp) and other inference projects. See [SOURCES.md](SOURCES.md) for specific relationships, pinned revisions, and licensing.

## Help wanted

We welcome independent measurements and narrowly scoped contributions: AMD RDNA3/RDNA4 and NVIDIA tests, HIP/CUDA parity, Windows resource ownership, prefill and multi-GPU scheduling, MTP/NG6 correctness, reproducible builds, and benchmark methodology.

Start with [CONTRIBUTING.md](CONTRIBUTING.md), [build notes](BUILDING-EXL3.md), and the issues. A useful report includes your hardware, OS/driver/SDK, exact commit, quant/model, flags, context/slots, baseline, measured result and raw sanitized logs.

Do not download an upstream Strata installer expecting it to contain this experimental EXL3 port. No model weights are distributed here.

## License

Original Strata code and project contributions are MIT; incorporated components retain their own licenses and notices. In particular, Radiance-derived oracle code and any Apache-2.0-derived portions remain subject to Apache-2.0. See [LICENSE](LICENSE), [SOURCES.md](SOURCES.md), and [licenses/](licenses/). This is an independent fork, not an endorsement by any upstream project.
