# a19 — Related work vs our over-refusal problem (2026-12-04)

Our symptom (v26a s100, recall_diag): 55/80 TOLD questions refused; memory raises the right answer's log-prob in 82% of them;
L18 p_found .49 on those; forcing p_found=1 recovers only 20%. Refusal was taught by SFT (CTX_NEVER=1.0, NEVER_W=3, HARD_NEG=.5).

| Work | What it shows | Relevance to us |
|---|---|---|
| Cheng et al. 2024, "Can AI Assistants Know What They Don't Know?" (Idk dataset) | SFT on "I don't know" makes models **over-conservative, rejecting known questions**; preference optimisation (DPO) reduces it | Same symptom, same cause (SFT refusal). Supports **B: DPO twins** |
| R-Tuning (Zhang et al., NAACL 2024) | Label refusal by whether the model *actually* gets the item right (certain/uncertain split), then tune | Our refusal labels ignore what memory can deliver. Use **memory-derived labels** (refuse only where recall_diag says memory lacks it) |
| Refusal Tokens (Jain et al., COLM 2025) | Separate [refuse] token; threshold its prob at test time → move the trade-off **without retraining** | Supports **A: decouple decision from generation**; one trained model, tunable operating point |
| Divide-Then-Align (ACL 2025) | 4 quadrants (in/out of knowledge × answerable/not), DPO pairs per quadrant | Template for building our twin preference pairs (told/never × near/far) |
| Abstention survey (Wen et al. 2024), AbstentionBench, Abstention-F1 | Standard metric balancing correct abstention vs over-abstention | Adopt **Abstention-F1 + told accuracy** as our single score instead of ad-hoc CHECK |
| Larimar (IBM, ICML 2024) + "Generation Constraint Scaling" (2024) | Fixed-size associative episodic memory; **scaling the memory readout** reduces hallucination without training | Cheap test: scale y_fast/y_med readout at eval (D2-like) |
| Titans (Google, 2025) | Test-time neural memory, surprise-gated writes, decay | Our RLS/pool write ≈ this family; surprise gating could cut interference |
| Zoology / MQAR (ICLR 2024) | Recall in fixed-state models limited by state size; input-dependent mixing needed | If specificity test shows bag-of-values, the bottleneck is binding capacity → **C** |

## Proposed decision (pending the specificity diag running now)
1. If memory is question-specific (spec > 0): **A + R-Tuning labels** first (cheap), then **B (DPO twins)**.
2. If bag-of-values: **C** (relation-keyed writes / binding), informed by MQAR/Titans.
3. Score everything with Abstention-F1 + told accuracy on one platform (Modal bf16).
