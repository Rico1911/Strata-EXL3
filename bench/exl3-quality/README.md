# Matched quality evaluation — November 24–25, 2026

These are the original matched **22 trial** results from AMD Ryzen AI Max+ 395 (Strix Halo). The custom tasks were newly generated with exact programmatically calculated integer answers (Python tracing and weighted graph problems). The common set includes 16 distinct tasks: graph-L4 4 trials, graph-L5 6, trace-L4 4, trace-L5 8. The comparison uses the intersection of task ID and repetition across all three original grading files.

| Configuration | Correct / 22 | Accuracy |
|---|---:|---:|
| Strata, Unsloth UD-IQ4_XS v3.1 | 15 | 68.2% |
| Strata, Unsloth UD-Q4_K_XL v3.1 | 15 | 68.2% |
| Crucible v0.38.1, EXL3 4.05 bpw h6_ng6 | 20 | 90.9% |

The original IQ4_XS run had 32 trials (25 correct); only the 22 matched trials are used above. All requests were sequential, reasoning effort requested xhigh, no client output cap. Crucible used Qwen thinking sampling temperature 1.0, top_p 0.95, top_k 20, min_p 0, no forced thinking-answer room. Strata used its native profile with xhigh override. Engines, quantization and effective behavior differ; repeated trials are not independent unique questions. This small cross-engine study does not prove universal superiority, quantization-only causality or Windows-port parity.

[results.json](results.json) contains the sanitized original tasks, expected integer answers, trial IDs/repetitions, graded model answers, pass flags, token counts and finish reasons. No private endpoints or raw reasoning traces. Public prompts can now be contaminated; generate fresh tasks for future holdouts.

## Unscored SVG task

Prompt: “Generate an SVG of a capybara balancing on a unicycle while juggling three teapots. Answer with one complete, self-contained SVG document (viewBox 0 0 800 800), no external resources.”

| Configuration | Completion tokens | Elapsed seconds |
|---|---:|---:|
| IQ4_XS | 27,220 | 523.9 |
| Q4_K_XL | 25,864 | 554.2 |
| Crucible EXL3 | 38,744 | 584.2 |

![Original side-by-side rendered SVGs](compare-3.png)

[IQ4_XS](iq4xs.png) · [Q4_K_XL](q4kxl.png) · [EXL3](crucible.png). All finished normally. This is a subjective illustration, not an extra scored reasoning task or a controlled speed comparison.
