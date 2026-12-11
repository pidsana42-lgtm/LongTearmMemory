# Pre-registration: held-out root-finding test

Written 2026-12-09T16:19:05Z (UTC), BEFORE any held-out family is downloaded or scored.
sha256 of mother_compare.py at registration: 9b689d8bae682721ce12a439adc4e04cb880f3e350a39204bc8d9e50921ec6ab

## Primary rule (fixed)
right-angle v2 ("collinear chains"): score(c) = max over pairs (i,j) of min(|cos∠c(i,j)|, col),
col = min(D_ci + D_ij − D_cj, D_cj + D_ij − D_ci) / D_ij; root = argmin score. Base-free.

## Secondary rules (reported, not selected)
right-angle v1 (original), core-filtered v1, combined (core + v2), MoTHer (kurtosis + Edmonds, λ=0.3), MoTHer rev.

## Metrics
1. PRIMARY: with the base included as a candidate, is the base chosen? (count over held-out families)
2. SECONDARY: with the base hidden, oracle distance of the chosen root vs. the best release.

## Development results (already seen; NOT evidence)
v2: base chosen 4/5; hidden picks 1.14, 1.14, 5.51, 9.31, 2.41 (best 1.14, 1.14, 0.23, 6.39, 2.41).

## Held-out families (fixed now)
- meta-llama/Llama-3.2-1B (weights via unsloth/Llama-3.2-1B), instruct unsloth/Llama-3.2-1B-Instruct
- HuggingFaceTB/SmolLM2-360M, instruct HuggingFaceTB/SmolLM2-360M-Instruct
- google/gemma-3-1b-pt (weights via unsloth/gemma-3-1b-pt), release unsloth/gemma-3-1b-it (known unrelated run)
- Qwen/Qwen2.5-1.5B, instruct Qwen/Qwen2.5-1.5B-Instruct

## Release-set construction (fixed now, same rule as heavy-12)
Hub models tagged base_model:finetune:<base> with the base's exact parameter count, top 150 by downloads,
screened by HTTP range reads of probe tensors; keep children ≥ 2% from the base (oracle, scenario rule:
a hidden base has no public near-copies) and closer to the base than to the instruct model; drop near-duplicates
(< 0.5% apart); keep at most 14 by downloads; add the instruct release. Families with < 4 releases are reported as such.
No rule or threshold will be changed after held-out results are seen.

## Outcome (appended after the held-out runs, 2026-12-09)
Primary (collinear v2): base chosen 4/4; best release chosen with base hidden 4/4
(Llama-3.2-1B 2.66%, SmolLM2-360M 1.20%, gemma-3-1b 0.69%, Qwen2.5-1.5B 0.80%).
MoTHer: 2/4 and 3/4. Original right-angle: 2/4 and 1/4.
Deviations: (1) the Llama run hit a Hub 429 rate limit and was rerun with retries and lower concurrency
(download code only; rule unchanged); (2) mother_compare.py labels the core+collinear combination
"PRE-REGISTERED" by mistake: this file governs; both coincide on all held-out sets.
