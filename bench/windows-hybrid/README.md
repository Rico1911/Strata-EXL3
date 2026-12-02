# Windows hybrid EXL3: measured lab results

Two R9700 32 GiB cards and one RTX 3080 Ti 12 GiB, Ryzen 9 5950X, 96 GiB host RAM, native HIP/CUDA, Qwen3.8-Flash-Next EXL3 4.05 bpw h6_ng6. Original weights, NG6/PLE, MTP/spec 4 and INT8 KV. Six configured slots, 262,144 configured context per slot. Dual comparison uses the same EXL3 checkpoint and production-style flags. Split 20, hybrid worker up to 2600 expert pairs. This is a source candidate, not an installer or certified binary.

## Long prefill (Cand54)

Three alternating dual/hybrid pairs plus one A/A control per arm and length, 32 boots in total. Medians of the three paired runs. One fresh long prompt alone, then one fresh long prompt beside five decoding requests; zero reused tokens, no guard stops. One boot per arm and length. Prefill tokens/s below are for the alone phase; RAM is minimum available host RAM across the workload.

| Fresh prompt | Dual tok/s | Hybrid tok/s | Change | Dual free GiB | Hybrid free GiB |
|---|---:|---:|---:|---:|---:|
| 32K | 2213 | 2324 | +5.0% | 21.4 | 17.0 |
| 64K | 2533 | 2666 | +5.3% | 20.3 | 16.1 |
| 96K | 2633 | 2751 | +4.4% | 19.2 | 15.0 |
| 128K | 2549 | 2678 | +5.1% | 18.0 | 14.2 |

The hybrid cold-expert memory fix removes a duplicate complement copy: 16.30 to 11.07 GiB of resident expert RAM in the earlier controlled lab configuration (-5.23 GiB). This is not a reduction of total process memory or proof of lower RAM than dual: the matched hybrid ladder still uses approximately 4 GiB more host RAM. The 128K busy post-prefill decode median is 122.1 vs 127.2 tok/s (-4.0%); decoding during long prompt reads stalls in both engines. Full long-context forced-logit and needle checks, six simultaneously populated long contexts, and 262K actual occupancy remain open.

## Short-context C6 (earlier Cand49, architecture evidence)

Same dual/hybrid matched protocol, three alternating pairs plus A/A. Maximum actual populated context about 1,020 tokens per slot. Aggregate emitted throughput includes the request lifecycle; steady throughput measures the continuous decode phase.

| Metric | Dual | Hybrid | Change |
|---|---:|---:|---:|
| Aggregate emitted tok/s | 112.23 | 122.61 | +9.25% |
| Steady decode tok/s | 167.01 | 168.39 | +0.83% |

Earlier teacher-forced comparison: 3,100 rows, top-1 agreement 99.58%, mean KL 0.000229. Not bit-identical or evidence of full model quality. Cand49 and Cand54 are separate measurement snapshots, not a combined speedup. See results.json for sanitized per-run values. No raw private prompts, model files, host paths or internal logs are distributed.

## Release boundaries

The hybrid path is opt-in (STRATA_SPLIT_EP_TI=1); a native CUDA worker executable and compatible runtimes are required. No promise of universal GPU or context support. New grouped CUDA narrow-expert, DMA and transfer-overlap experiments, worker working-set trim, AMD E17d and CPU PLE-hoist experiments are not part of this candidate. They require their own engine-level acceptance. Exact public release build and native runtime validation are separate from these lab measurements.
