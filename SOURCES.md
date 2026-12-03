# Source provenance and credits

This is an experimental integration, not a newly invented EXL3 format. Please preserve original authorship and license notices in contributions.

## Source base

- [Strata 0.2.20](https://github.com/Niko1221/Strata/tree/2e87c08db18aa4577c22fd623d6ba53252719d63) (MIT): original engine, server and application.
- Local PR20 integration baseline `aad5ab771f81bbcc82a88aed0d7e02bae0c9573a` combines the v0.2.20 base with prior HIP/RDNA changes. This integration SHA is **not** an upstream GitHub commit.
- Initial public source exported from the committed lab snapshot `edff87c1c4ad2abbcde9858482d0d44653451c62` (private source identifier, not a public link). No private Git history is published.

## Implementations and reference projects

| Source | Reviewed pin / location | Relationship |
|---|---|---|
| [nasone32/Strata-EXL3-fork](https://github.com/nasone32/Strata-EXL3-fork/tree/3069c310e4777249706500be3f6c1725c02ac1eb) | 3069c310 | MIT. Loader, dense roles, EXL3 codec and NG6 port. |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) | upstream and PRs #626, #627, #630 | MIT. EXL3 format/quantization, RDNA kernels, MTP and TP research. |
| [Radiance EXL3](https://github.com/Dyluhn/radiance-exl3/tree/c88ba2b4601ef93ad6fa30b338af9228bba91c4c) | c88ba2b | Apache-2.0. Independent C decoder oracle, grouped prefill and activation transforms; retain LICENSE/NOTICE. |
| [Crucible](https://github.com/jaedync/crucible-strix-halo) | 77366e6 | Apache-2.0. Strix Halo EXL3 quality reference, sparse draft head, lookahead and state correctness. |
| [RANMA.cpp](https://github.com/saturnsky/ranma.cpp) | 18734d1 | MIT. Repacking, row decoding, split-K and mixed backend reference. |
| [BBQ2077/exl3-windows-gfx1201](https://github.com/BBQ2077/exl3-windows-gfx1201) | d20e8dd | Research reference for RDNA4 multi-row kernels and Windows NG6 gathering. Mixed licensing: no AGPL LiLiCorr/TandemLLM code may be imported into this project. Check exact component license before adaptation. |
| [llama.cpp](https://github.com/ggml-org/llama.cpp), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | current code / relevant PRs | GGUF baselines, MoE placement, scheduling and host/GPU memory ideas; no automatic EXL3 compatibility. |
| [Project Maya](https://github.com/mw00/project-maya) | EXL3 RDNA4 notes | Kernel/WMMA research reference. |
| [HRX Loom](https://github.com/ROCm/hrx-loom-library), [HRX System](https://github.com/ROCm/hrx-system) | upstream | GDN/QSA and native ROCm scheduling research. |
| [vLLM](https://github.com/vllm-project/vllm), [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB), [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | upstream | Expert placement, routing, scheduling and load-balancing research. |

The reference list describes research and provenance, not a claim that every optimization or implementation is incorporated. Review the license and notice at the exact revision before porting code. Keep copyright headers intact, add component-level licensing where required, and include origin URL, revision and changes in each adaptation. Original Strata third-party notices remain in their respective directories. Additional license copies and notices are in [licenses/](licenses/).

## v0.2.2 mechanism provenance

The host PLE decoder hoist is an original arithmetic refactor of this engine's MIT scalar decoder. The RDNA4 fragment guard is an original local adaptation of the live-row mechanism in [ExLlamaV3 #627](https://github.com/turboderp-org/exllamav3/pull/627) (MIT, reviewed revision c941019f). Marginal MTP admission is original local C++ informed by per-slot attribution in llama.cpp (MIT, b37e07286976fc9e6569), cost pricing in vLLM (Apache-2.0, 28d3d4923bd9dbd579dd), and adaptive probe/EMA ideas in SGLang (Apache-2.0, 3001be726d8090a4d499). No third-party code text was copied for these three changes; existing notices are retained.

## v0.2.3 mechanism provenance

MIT Strata adaptations, reviewed against pinned upstream PR heads and the existing MIT license:
- [#7652](https://github.com/Niko1221/Strata/pull/7652) c1a05f7eb159b72ee96bda02605ec6d75bda2a98: spaced checkpoints; local exact RAM accounting and allocation-free selection/reclaim.
- [#7656](https://github.com/Niko1221/Strata/pull/7656) b1ce2a4c8bb2f28b24c9c206f57948e046f9e0a4: partial session-file read.
- [#7657](https://github.com/Niko1221/Strata/pull/7657) d3ea6c577c7668d12b92d3ba10270342900030af: fork matching, locally opt-in and constrained to mountable checkpoint depth.
- [#7699](https://github.com/Niko1221/Strata/pull/7699) 93e43e2534c01312f5ebc0b8d9b307f69fbc4927: missing donor fallback.
- [#7710](https://github.com/Niko1221/Strata/pull/7710) bdb2e5432f05c3b14d8d2fd4eb694b656805d0de: terminal MTP cell maintenance.
- [#7724](https://github.com/Niko1221/Strata/pull/7724) 6a2465b4bcf97f4e1dffd543015f948341875868: pin alias skip, retaining local Linux HIP handling.

Snapshot ordering and solo pipeline default gating are local changes. Existing Strata MIT copyright and test provenance comments are retained. No private Git history is distributed.

## Explicit Apache-2.0 attribution

The independent oracle in `engine/tests/exl3_ref/` is vendored from Radiance (Apache-2.0) and adapted for the local parity tests. Its code remains Apache-2.0; the license and NOTICE are under `licenses/Radiance/`. The original ExLlamaV3 MIT notice is also retained. Crucible reference notices are retained in `licenses/Crucible/` for relevant derived portions. Do not redistribute models under the repository's software license.

## Heterogeneous integration candidate

The existing Strata expert-parallel transport (including its HIP adaptation of upstream PR #1798), scheduler, expert-cache complement and prefill GEMM path are reused. The native Windows HIP/CUDA cross-process worker, ownership orchestration and mapping glue are project adaptations; the compute kernels remain from the cited engine/EXL3 base. Candidate snapshot: 0ca68d6c55276e2dfc469c9f35f609340c273d71. No private research history or other inference-engine code is imported by this candidate delta.
