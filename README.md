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

The targets are **not** claims that all configurations already work. Full Windows C6/long-context model-quality acceptance and full MTP parity remain open. Three-owner native HIP/CUDA EP is a separate lab prototype: all 24,576 expert pairs have unique owners, with approximately +9% matched C1 decode in two paired tests and token parity; prefill remains slower and C6 EP is not yet implemented. Those mixed-GPU results are **not shipped in the basis source alpha**. This source preview is not a production installer or a supported binary release. See [CHANGELOG](CHANGELOG.md), [building](BUILDING-EXL3.md) and [release process](RELEASING.md).

## Where we started / references

Strata 0.2.20 is the upstream public base. The port is based on a locally developed PR20 integration branch, including prior RDNA and HIP work, plus the EXL3 loader and subsequent fixes. The initial public snapshot excludes private history, internal agents, machine-specific launchers, model files and unpublished test logs.

We stand on work by [Strata](https://github.com/Niko1221/Strata), [nasone32's Strata EXL3 fork](https://github.com/nasone32/Strata-EXL3-fork), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Radiance](https://github.com/Dyluhn/radiance-exl3), [Crucible](https://github.com/jaedync/crucible-strix-halo), [RANMA.cpp](https://github.com/saturnsky/ranma.cpp) and other inference projects. See [SOURCES.md](SOURCES.md) for specific relationships, pinned revisions, and licensing.

## Help wanted

We welcome independent measurements and narrowly scoped contributions: AMD RDNA3/RDNA4 and NVIDIA tests, HIP/CUDA parity, Windows resource ownership, prefill and multi-GPU scheduling, MTP/NG6 correctness, reproducible builds, and benchmark methodology.

Start with [CONTRIBUTING.md](CONTRIBUTING.md), [build notes](BUILDING-EXL3.md), and the issues. A useful report includes your hardware, OS/driver/SDK, exact commit, quant/model, flags, context/slots, baseline, measured result and raw sanitized logs.

Do not download an upstream Strata installer expecting it to contain this experimental EXL3 port. No model weights are distributed here.

## License

Original Strata code and project contributions are MIT; incorporated components retain their own licenses and notices. In particular, Radiance-derived oracle code and any Apache-2.0-derived portions remain subject to Apache-2.0. See [LICENSE](LICENSE), [SOURCES.md](SOURCES.md), and [licenses/](licenses/). This is an independent fork, not an endorsement by any upstream project.
