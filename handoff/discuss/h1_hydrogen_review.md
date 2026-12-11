# Peer Review: *Bound but Not Known: Diagnosing Recall, Abstention and Capacity in a Fixed-Size In-Layer Memory for a Small Language Model*

## 1. Summary

This paper diagnoses why a fixed-size, multi-layer neural memory integrated into Qwen3.5-0.8B struggles to distinguish remembered facts from unstated ones despite retaining fact-binding information in its memory modules. Using two memory-only interventions (value-removed twins and relation swaps) alongside layer-wise logit-lens probing, the authors find that relation-specific binding emerges at layer 18, whereas the answer-or-refuse decision occurs prematurely at the first answer token—where memory signal is weak—and is dominated by an abstain head that ignores discriminative features and downstream layers that ignore the head. To address this, they propose *restate-then-decide* with twin training, head retraining, and post-layer-18 LoRA fine-tuning, improving held-out told-vs-twin separability ($d'$ from $0.55$ to $1.35$) and recall ($0.470$ to $0.534$), while candidly demonstrating that recall collapses to zero by 150 facts where the 43 MiB fixed state still exceeds the in-context KV cache.

---

## 2. Strengths

1. **Memory-only causal controls (`\S\ref{sec:protocol}`).** Constructing value-removed twins (same question, same weights, same unrelated messages, differing only in whether the answer-bearing messages were written) and relation swaps (exchanging two told values within an episode) is an elegant way to isolate what the in-layer memory itself contributes beyond language priors or prompt artifacts.
2. **Sharp mechanistic diagnosis of the abstention failure (`\S\ref{sec:findings}`, Figure~\ref{fig:valuelens}).** Showing the mismatch between where the model commits to answering/refusing (the first token after the question, decision AUC $0.54$–$0.58$) and where memory readout is informative (the value slot after restating the frame, value-slot AUROC $0.803$ / gold-value probability AUC $0.88$–$0.90$), together with the $\pfound = 1$ intervention recovering only $20\%$ of false refusals, provides a clear explanation for why standard refusal SFT slides along an iso-$d'$ threshold curve (Figure~\ref{fig:tradeoff}).
3. **Methodological honesty and threshold-free evaluation (`\S\ref{sec:experiments}`, `\S\ref{sec:limits}`).** Reporting $d'$ and scenario-clustered paired bootstrap confidence intervals alongside raw refusal rates exposes threshold-shifting artifacts in refusal training, and the explicit capacity sweep (Figure~\ref{fig:capacity}) and LongMemEval evaluation (Appendix~\ref{app:lme}) clearly document the system's practical failure modes rather than hiding them.

---

## 3. Weaknesses (Ranked by Severity)

### W1. [Major — Confound] Value-removed twins are not length- or occupancy-matched, compromising both the diagnostic and the 7-parameter head fix
* **Location:** `\S\ref{sec:protocol}` (L181–186), `\S\ref{sec:method}` (L261–263), `\S\ref{sec:limits}` (L363–364), Appendix~\ref{app:v30} (Table~\ref{tab:arms30b}).
* **Issue:** Held-out scenarios average only $3.94$–$3.98$ facts (Appendix Table~\ref{tab:data}), and `v31a` retrains only 7 scalar parameters of the layer-18 abstain head on told vs. value-removed twin pairs (`\S\ref{sec:method}` L261–262, Appendix Table~\ref{tab:arms30b} L227–228). Because dropping the message(s) containing $v$ removes a substantial fraction of writes into $B$ and $G$, the twin memory state has systematically lower write mass/occupancy than the told state. A 7-parameter classifier over read-familiarity statistics can exploit total memory norm/occupancy (e.g., $\operatorname{tr}(G)$ or $\|y_{\text{fast}}\|$) rather than whether the *specific queried fact* is present. Crucially, `v31a` and `v31b` are **never evaluated on length-matched absent facts** such as `never_told` (same memory A, question from scenario B; Table~\ref{tab:nevertold}) or LongMemEval abstention (Table~\ref{tab:lme})—where `v30g`, despite $d'=1.05$ on twins, collapses to **$0.033$ ($1/30$)** abstention accuracy.
* **Concrete fix:** (1) Evaluate `v31a` and `v31b` on `never_told` (Table~\ref{tab:nevertold}) and LongMemEval (Table~\ref{tab:lme}) to test whether the $d'$ gain generalizes when memory occupancy is identical between told and absent queries; (2) add a **filler-matched twin control** where the dropped message is replaced by an unrelated message of matching token count so $B$ and $G$ have matched total write volume.

### W2. [Major — Incomplete Evidence & Missing Ablations] `v31b` is single-seed, misses pre-registered gates, and conflates four simultaneous design changes
* **Location:** `\S\ref{sec:experiments}` (Table~\ref{tab:results}, L319–326), `\S\ref{sec:limits}` (L358–362), Appendix~\ref{app:v30} (Table~\ref{tab:arms30b}).
* **Issue:** Between `v30g` ($d'=1.05$) and `v31b` ($d'=1.35$), four things change simultaneously: (i) removing `conf_x` and retraining the 7-parameter head (`v31a`), (ii) initializing from `v31a` instead of `v21a`, (iii) freezing memory and layers 6–18, and (iv) training LoRA only on layers 19–23. Without intermediate ablations, it is impossible to tell whether `v31b`'s improvement comes from the repaired head or merely from freezing the memory and early layers. Moreover, `v31b` uses a single training seed, misses two pre-registered thresholds (`0.854` vs. `0.86` AUROC; `+2.4%` vs. `+2%` perplexity), and does not include a causal intervention (clamping $\pfound \in \{0,1\}$ in `v31b`) verifying that layers 19–23 now genuinely rely on $\pfound$.
* **Concrete fix:** Run a 3-seed training evaluation for `v30g` and `v31b`; add ablations for (a) LoRA 19–23 from `v21a` without head retrain, (b) full-model `v30g`-style training from `v31a` (with `conf_x` off), and (c) clamping $\pfound=0$ and $\pfound=1$ at layer 18 in `v31b` to confirm downstream causal dependence.

### W3. [Major — Reproducibility & Specification] Core components of the memory system, abstain head, and evaluation are mathematically unspecified
* **Location:** `\S\ref{sec:memory}` (L143–170), `\S\ref{sec:protocol}` (L193–199), `\S\ref{sec:experiments}` (Table~\ref{tab:results}), Appendix~\ref{app:dims}–\ref{app:lineage}.
* **Issue:** The paper cannot be reproduced or verified mathematically from the text:
  1. **Abstain head:** `\S\ref{sec:memory}` (L163) mentions "read-familiarity features" without giving any formula for $\pfound$, defining `conf_x` (Appendix Table~\ref{tab:arms30b} L223), or explaining how a `17,447`-parameter head with a `1024-wide` projection (Appendix L112, L184) reduces to "7 effective parameters" in `v31a` (L262).
  2. **Layer 12 and Layer 22 modules:** `\S\ref{sec:memory}` (L169) states they "follow the same structure without an abstain head", yet Appendix Table~\ref{tab:dims} shows they lack both $G$ (making Eq.~1 impossible) and the layer-21 semantic write. Their actual write/read equations are never given.
  3. **Fast store and slot consolidation:** Eq.~(1) omits the forget-gate update equations, session-gap decay rule, ridge $\lambda$, momentum of $B$ (listed in Table~\ref{tab:dims} L25), and the exact consolidation/top-2 slot-routing equations.
  4. **Evaluation definitions:** Table~\ref{tab:results} omits the inference precision (`bf16` vs. `fp32`), how `recall`/`told refusal`/`twin refusal`/`twin leak` are extracted from free generation, and how the single "refusal token" in the decision lens (`\S\ref{sec:protocol}` L194–195) is chosen across English and Thai.
* **Concrete fix:** Add a concise mathematical appendix (or expand `\S\ref{sec:memory}` and Appendix~\ref{app:dims}) giving exact equations for L18 vs. L12/L22 write/decay/read, slot consolidation, $\pfound$ features, `conf_x`, and exact generation-scoring / precision details.

### W4. [Major — Experimental Control] Relation swap uses non-type-matched partners, yielding a weak free-generation effect (19% vs. 12%)
* **Location:** `\S\ref{sec:findings}` (L211–218), `\S\ref{sec:limits}` (L363–365).
* **Issue:** Swapping random facts across an episode often pairs incompatible semantic types (e.g., a date with a pet's name). Under a forced answer prefix ("Your cat's name is"), type mismatch suppresses both candidates in free generation (swapped value produced in only $19\%$ of swapped episodes vs. $12\%$ original, leaving $69\%$ neither) and complicates interpreting why the swapped value only wins $56\%$ of forced-frame log-odds comparisons (vs. the apparent $93.6\%$ unswapped rate).
* **Concrete fix:** Partition held-out scenarios with $\ge 2$ facts of the same semantic type (e.g., two person names, two cities, two dates) and report the relation swap specifically on **type-matched pairs** alongside the random-partner result.

### W5. [Moderate — Scope & Practicality of Method] Restate-then-decide relies on synthetic answer templates that fail to transfer to natural QA
* **Location:** `\S\ref{sec:method}` (L250–252), `fig_method.tex` (L34–43), Appendix~\ref{app:lme} (Table~\ref{tab:lme}, L330–332).
* **Issue:** Restate-then-decide requires training and generating a template-derived answer prefix ("Your cat's name is... you haven't told me that") before the decision point. On LongMemEval—which has open-ended questions without a fixed restatement frame—`v30g` achieves only **$0.033$** ($1/30$) on abstention questions (Appendix Table~\ref{tab:lme}). Even on the synthetic held-out set, `v31b` still answers **$47.3\%$** of value-removed twins (`twin refusal = 0.527`, `twin leak = 0.089`), meaning almost half of unstated facts still elicit hallucinated or leaked answers.
* **Concrete fix:** Explicitly scope restate-then-decide as a diagnostic/synthetic-template intervention (or test whether a model-generated restatement without ground-truth frame templates preserves the $d'$ gain on LongMemEval abstention).

### W6. [Moderate — Selective / Missing Reporting of Described Variants]
* **Location:** `\S\ref{sec:method}` (L264–265), Appendix~\ref{app:data} (L86–87), Appendix~\ref{app:v30} (Table~\ref{tab:arms30}), `fig_method.tex` (L1).
* **Issue:** `v30a--d` (gradient routing variants) are allocated a full settings table (Table~\ref{tab:arms30}) and mentioned in `\S\ref{sec:method}`, and `v32a` ("capacity pilot") is described in Appendix~\ref{app:data} (L86–87), yet **no results are reported for either `v30a--d` or `v32a`** anywhere in the paper or appendix. (Similarly, `fig_method.tex` L1 retains a stale comment referencing a deleted panel `(b) gradient routing`.)
* **Concrete fix:** Report the held-out/screening metrics of `v30a--d` and `v32a` in Appendix~\ref{app:extra} (or remove `v32a` and Table~\ref{tab:arms30} if they are excluded from the study).

### W7. [Minor — Unexplained Memory Accounting & Dangling Quantities]
* **Location:** `\S\ref{sec:findings}` (L212), Appendix~\ref{app:dims} (Table~\ref{tab:dims}), Appendix~\ref{app:extra} (L282–283).
* **Issue:** (a) In Table~\ref{tab:dims}, Layer 12/22 tensors sum cleanly to $12.50\text{ MiB}$ ($(2\cdot 512\cdot 1088 + 8\cdot 256\cdot 1024 + 64\cdot 1024)\times 4 / 1024^2 = 12.50$), whereas Layer 18 adds $1088\times 1088 \times 4 / 1024^2 = 4.52\text{ MiB}$, totaling $17.02\text{ MiB}$ rather than the reported $18.0\text{ MiB}$; (b) `$1 - 0.936 \approx 6\%$` (`\S\ref{sec:findings}` L212) uses `0.936` without ever stating what it is; (c) Appendix~\ref{app:extra} (L282–283) cites baseline `$d = -2.9$` without stating the checkpoint, split, or precision.
* **Concrete fix:** Account for the remaining ~$0.98\text{ MiB}$ in Layer 18, explicitly define `0.936` as the unswapped win rate of $v$ over $x$, and specify the checkpoint/split/precision for `$d=-2.9$`.

---

## 4. Unsupported Claims & Internal Inconsistencies

1. **Contradictory layer architecture between main text and appendix:**
   * *Main text (`\S\ref{sec:memory}`, L169):* `"Layers 12 and 22 follow the same structure without an abstain head."`
   * *Inconsistency:* Appendix Table~\ref{tab:dims} (L27, L30) states that Layers 12 and 22 have **no** `Ridge key statistic G` (`---`) and **no** `Semantic write (pooled from layer 21)` (`no`), so they do not follow the structure in Eq.~(1) or L143–155.

2. **Contradictory base `v21a` abstain-head AUROC (`0.556` vs. `0.75`):**
   * *Main text (`\S\ref{sec:experiments}`, L319–320):* `"Head retrain raises the head's own told-vs-twin AUROC from 0.556 to 0.892 (0.892, 0.894 and 0.893 over three seeds)"` (and Abstract L53: `"lifts its accuracy from 0.56 to 0.89 AUROC"`).
   * *Inconsistency:* Appendix Table~\ref{tab:nevertold} (L268–270) reports for `v21a` that `$\pfound$ AUC (told vs. twin, bf16)` is **`0.75`**. Neither section explains the $0.194$ discrepancy (e.g., different token position or dataset). Also, calling AUROC "accuracy" in the Abstract is inaccurate.

3. **Conflating `Value-slot AUROC` with `decision token` for `v21a`:**
   * *Table~\ref{tab:results} caption (L295–296):* `"Value-slot AUROC: teacher-forced refuse-vs-answer log-odds at the decision token, told vs. twin (409 pairs)."` (reporting `0.803` for `base (v21a)`).
   * *Inconsistency:* `\S\ref{sec:findings}` (L228) states that for `v21a`, `"At the first answer token (Figure~\ref{fig:valuelens}b), told and twin states match through layer 11 and barely diverge after (decision AUC 0.54 at layer 18 and 0.58 at layer 23)."` For `v21a`, the decision token is the first answer token (AUC $0.58$), not the value slot ($0.803$); additionally, `\S\ref{sec:experiments}` L324 refers to `0.854` as `"decision AUROC"`, mixing the two terms.

4. **Claiming told-vs-never-told separability when only told-vs-twin was measured:**
   * *Abstract (L54–55):* `"doing both gives the best behaviour we observe, with better recall and roughly 2.5 times the told-versus-never-told separability of the starting model."`
   * *Main text (`\S\ref{sec:experiments}`, L328–330):* `"Head retrain + LoRA separates told from never-told questions better than both ($d'=1.35$) and wrongly refuses far fewer told questions (0.10 vs. 0.19--0.26), but recalls less."`
   * *Unsupported claim:* $d'=1.35$ vs. $0.55$ ($2.45\times$) in Table~\ref{tab:results} measures **told vs. value-removed twin** pairs, not `never_told` (unseen cross-scenario) questions. `v31b` is never evaluated on `never_told` (Table~\ref{tab:nevertold}) or LongMemEval abstention (Table~\ref{tab:lme}), where `v30g` ($d'=1.05$ on twins) scores **$0.033$**.

5. **Claim that refusal SFT "mostly converts wrong answers into refusals":**
   * *Main text (`\S\ref{sec:findings}`, L237):* `"Appendix~\ref{app:extra} adds that refusal SFT mostly converts wrong answers into refusals, and that layer 18 does most of the memory's work."` (Repeated in Appendix~\ref{app:extra} L261.)
   * *Inconsistency:* In Appendix Table~\ref{tab:nevertold} (L270–271), moving from `v21a` to `v26a (refusal SFT)` drops `Told recall` from **`0.52` to `0.29`** ($-0.23$), and L258–259 reports that `65% of told questions are refused` in bf16. Refusal SFT strongly converts *correct* told answers into false refusals as well (and Appendix L260 notes `v26a` also changed slot addressing, confounding attribution).

6. **Inconsistent training step counts and base checkpoint across `v30` and `v31`:**
   * *Main text (`\S\ref{sec:method}`, L260):* `"All start from the base checkpoint (v21a) and train for 100 steps with these ingredients."`
   * *Inconsistency:* (a) `v31b` starts from `v31a`, not `v21a` (Appendix Table~\ref{tab:arms30b} L218); (b) Appendix Table~\ref{tab:lineage} (L169) lists `50--200` steps for `v30e--g`, Table~\ref{tab:arms30b} (L224) lists `100` (`v30e`), `100 (+100)` (`v30f`), `100 (+50)` (`v30g`), and `400 episodes` (`v31a`), while Figure~\ref{fig:tradeoff} (`fig_tradeoff_capacity.py` L16) plots step-50 checkpoints (`v30e_s50`, `v30f_s50`) for double and single twins.

7. **Claim of "saturation around 10--20 facts" and `v21a` capacity mismatch:**
   * *Main text (`\S\ref{sec:intro}`, L89; `\S\ref{sec:limits}`, L355):* `"the memory saturates at around 10 to 20 facts"` / `"The memory saturates around 10--20 facts"`.
   * *Inconsistency:* Figure~\ref{fig:capacity}a shows no flat plateau up to 10–20 facts; recall drops monotonically from the smallest tested size (~4 facts: $0.48$ for `v30g`, $0.32$ for `v21a`) to ~9 facts ($0.33$ / $0.25$), ~18 facts ($0.28$ / $0.19$), and 36 facts ($0.11$ / $0.06$). Moreover, `v21a` starts at **$0.32$** in Figure~\ref{fig:capacity}a vs. **$0.470$** in Table~\ref{tab:results} without explanation, and Figure~\ref{fig:capacity} plots `v30g` and `v21a` rather than `v31b`.

8. **Unsupported `bf16` vs. `fp32` halving claim:**
   * *Main text (`\S\ref{sec:limits}`, L367):* `"bf16 roughly halves recall relative to fp32, so we compare only within one precision."` (Also Appendix L242–243.)
   * *Unsupported claim:* No table or experiment compares the same checkpoint in `bf16` vs. `fp32`. Comparing `v21a` in Table~\ref{tab:nevertold} (`fp32`, recall $0.52$) with Table~\ref{tab:results} (presumably `bf16`, recall $0.470$) shows only a $10\%$ relative difference, not halving; and if `bf16` really halved recall, evaluating Table~\ref{tab:results} and Figure~\ref{fig:capacity} in `bf16` rather than `fp32` is unjustified.

9. **Inconsistent abstain-head parameter count (`17,447` vs. `7`) and unanchored layer-ablation `$d$`:**
   * *Main text (`\S\ref{sec:experiments}`, L320–321):* `"Head retrain raises the head's own told-vs-twin AUROC from 0.556 to 0.892"` (with `"7 effective parameters"`, L262) vs. Appendix L184 (`17,447 parameters`).
   * *Appendix~\ref{app:extra} (L282–283):* `"Ablating layer 12 lowers answering ($d$ from $-2.9$ to $-4.8$), whereas ablating layer 18 increases it ($-2.9$ to $-1.7$)."`, whereas Figure~\ref{fig:valuelens}b (`lens_pair.py` L9–10) shows layer-23 $d$ of $-1.16$ (told) and $-1.96$ (twin), not $-2.9$.

---

## 5. Missing Baselines and Controls

### Essential
1. **Length-/occupancy-matched absent-fact controls for `v31a` and `v31b`:** Evaluate `v31a` and `v31b` on (a) `never_told` (Table~\ref{tab:nevertold}), (b) LongMemEval (Table~\ref{tab:lme}), and (c) filler-replaced twins (dropping the answer message and inserting a length-matched unrelated message) to rule out memory-norm/occupancy shortcuts.
2. **Causal component ablations separating `v31b` from `v30g`:**
   * LoRA 19–23 on `v21a` *without* head retrain (isolating freezing early layers/memory).
   * Full-parameter `v30g`-recipe training initialized from `v31a` (isolating `conf_x` removal + head retrain).
   * Restate-then-decide *without* twins (cross-scenario never-told only) and twins *without* restate-then-decide.
   * Clamping $\pfound \in \{0, 1\}$ in `v31b` (confirming downstream layers now use the repaired head).
3. **Fine-tuned in-context Qwen3.5-0.8B baseline:** Table~\ref{tab:results} compares memory models fine-tuned on the synthetic distribution against zero-shot/prompted Qwen3.5-0.8B. Fine-tuning Qwen3.5-0.8B (LoRA 6–23) with the same restate-then-decide and twin/never-told data in-context provides the fair upper bound.
4. **External retrieval / compressed-text baseline within the same 43 MiB budget:** A simple BM25 or dense-embedding retriever over stored user turns (which easily fits thousands of turns inside 43 MiB) paired with frozen Qwen3.5-0.8B is essential to contextualize whether in-layer memory offers any advantage under the stated fixed-footprint motivation (`\S\ref{sec:intro}` L65–68).

### Nice-to-Have
1. **Existing fixed-size in-layer memory baseline:** Compare against a published fixed-state memory architecture (e.g., Infini-attention, Larimar, or Titans-style test-time update) on the same Qwen3.5-0.8B backbone and held-out set, or clarify why `v6--v7` (Gated DeltaNet-2, looped memory) were dropped with quantitative numbers.
2. **Type-matched relation swap:** Restricting swap partners to the same entity/slot type (e.g., two names or two dates) to remove answer-frame type-prior confounds.
3. **Training-to-LongMemEval capacity bridge (`v32a`):** Reporting `v32a` (training on 16–40 facts, mentioned in Appendix~\ref{app:data}) to show whether longer training episodes mitigate the capacity collapse in Figure~\ref{fig:capacity}.

---

## 6. Clarity and Writing Issues

1. **Undefined quantities and project jargon:**
   * `0.936` in `\S\ref{sec:findings}` L212 appears without explanation.
   * `conf_x` (Appendix Table~\ref{tab:arms30b} L223), `"carbon abstain head"` (Appendix Table~\ref{tab:lineage} L165), and `"100 (+100)"` / `"100 (+50)"` step notation (Table~\ref{tab:arms30b} L224) are internal code/experiment artifacts that should be replaced with standard mathematical descriptions.
   * Checkpoint IDs (`v21a`, `v26a`, `v30e--g`, `v31a--b`, `v32a`) dominate prose and tables; using descriptive names consistently (and explaining why `v21a` rather than `v26a` is the base) would improve readability.
2. **Overloaded terminology (`decision AUC`, `value-slot AUROC`, `told vs. never-told`):**
   * "Decision AUC" means first-token AUC in `\S\ref{sec:findings}` (L228) and Figure~\ref{fig:valuelens}b, but refers to `v.-slot AUROC` in `\S\ref{sec:experiments}` (L324).
   * "Told-vs-never-told" is used in the Abstract (L52, L55) and `\S\ref{sec:experiments}` (L329) to describe told-vs-twin results, blurring two distinct evaluations (`twin` vs. `never_told`).
3. **Figure and caption completeness:**
   * Figure~\ref{fig:capacity} legend uses `"balanced twins"` and `"base"` while the caption only says `"the in-layer memory"`, and omits why the `+sys` in-context baseline spikes non-monotonically ($0.32 \to 0.61 \to 0.24 \to 0.31$).
   * Table~\ref{tab:results} omits inference precision (`bf16`/`fp32`) and exact metric matching criteria (exact match vs. substring vs. judge).
   * Appendix~\ref{app:extra} L288–291 reports general-knowledge accuracy (`0.80--0.86`) and leakage (`0.5--1.9%`) as aggregate ranges rather than per-checkpoint values in a table.
4. **Minor prose/formatting:**
   * Appendix~\ref{app:data} L44 uses `3,832` in prose vs. `3{,}832` in Table~\ref{tab:data}; Table~\ref{tab:dims} uses `18.0 MiB` (no thin space) vs. `43\,MiB` elsewhere; Table~\ref{tab:data} L70 refers to `"LongMem-TH/EN"` without defining it.

---

## 7. Scores & Recommendation

* **Soundness:** **2 / 4** (Fair — thoughtful memory-only controls and bootstrap CIs, but undermined by non-length-matched twin confounds on `v31a`/`v31b`, missing `never_told`/LongMemEval evaluation for `v31b`, single-seed training, missing ablations, and internal numerical/precision inconsistencies.)
* **Presentation:** **2 / 4** (Fair — clear narrative and clean plots, but lacks mathematical equations for L12/L22, slot consolidation, and the abstain head, leaves `0.936`, `conf_x`, and `v30a--d`/`v32a` dangling, and mixes inconsistent AUROC and precision claims.)
* **Contribution:** **2 / 4** (Fair — useful diagnostic protocol and candid negative capacity finding, but the system itself is underperforming and non-competitive, and the proposed fix is validated only on synthetic template restatements with a single seed.)
* **Overall:** **4 / 10** (Borderline Reject)
* **Recommendation:** **Workshop (Accept at a mechanistic interpretability / LLM memory workshop after fixing inconsistencies and adding length-matched controls; Reject for Main Conference in current form).** With the diagnostic framing sharpened, the mathematical specification completed, length-matched twin and `never_told`/LongMemEval evaluations added for `v31a`/`v31b`, and multi-seed ablations isolating head retrain vs. freezing L6–18, this could become a solid main-conference diagnostic/negative-result paper.
