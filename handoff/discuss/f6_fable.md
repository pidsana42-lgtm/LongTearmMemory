# f6 — v30 verdict, last experiment, paper framing, relswap audit (Fable)

**Verdict in one line:** v30 is not a clean negative. It is a **threshold shift with a small, transient gain in separability**. `min(gen_told, gen_twin)` is the wrong statistic and hides this. Spend the remaining credits on evals, not training, unless E2 below shows a separability gain. Then write a diagnostic paper.

## 1. Is v30 a negative result?

**Recomputed from `ops/evals/lightning_v30/*twin_gen.json`.** All files have the same 90 questions in the same order, so the comparisons are paired.

| ckpt | hit | told_ref | twin_ref | d' | acc/180 | err/180 | P(hit ∧ twin_ref) | twin_ref given told_hit |
|---|---|---|---|---|---|---|---|---|
| v21a | .411 | .256 | .478 | **.60** | .445 | .427 | .144 | .35 |
| v30a | .389 | .089 | .167 | .38 | .278 | .677 | .033 | .09 |
| v30e s50 | .311 | .467 | .856 | **1.15** | **.584** | **.183** | **.256** | **.82** |
| v30e s100 | .322 | .433 | .744 | .82 | .533 | .250 | .189 | .59 |
| v30f s50 | .333 | .422 | .778 | .96 | .555 | .233 | .256 | .77 |
| v30f s100 | .367 | .344 | .644 | .77 | .506 | .322 | .189 | .52 |
| v30f s200 | .400 | .233 | .467 | .65 | .433 | .450 | .122 | .31 |
| v30g s50 | .344 | .256 | .556 | .80 | .450 | .422 | .178 | .52 |
| v30g s100 | .411 | .256 | .556 | .80 | .484 | .388 | .189 | .46 |

Definitions:
- **d'** = z(twin_ref) − z(told_ref), the equal-variance signal-detection index. Unlike the raw separation twin_ref − told_ref, it does not depend on the threshold.
- **acc/180** = (hit + twin_ref)/2, the fraction of all 180 questions handled correctly.
- **err/180** = (told_wrong + twin_answered)/2, i.e. answers that are wrong or invented.

**What the table shows:**
- **Same-operating-point test.** v30g s100 and v21a have identical told behaviour: hit .411 and told_ref .256. Twin refusal is +.078, with a paired row-bootstrap 95% CI of [−.06, .21]. McNemar counts are 24 gained and 17 lost. **Not significant.** At n=90, a gain of .08 cannot be told apart from noise, because greedy refusals flip item by item (17 of v21a's refusals were lost).
- **Best checkpoint.** v30e s50 against v21a: Δseparation is +.17 [.04, .29], ΔP(hit ∧ twin_ref) is +.11 [.03, .20], and err/180 falls from .43 to .18, at a cost of −.10 recall. These figures are row bootstraps; a bootstrap clustered by scenario will be somewhat wider. This is a real gain in selective-prediction terms, but it is **one checkpoint chosen on the same 90 pairs**, so it carries selection bias.
- **Dynamics.** d' rises fast (s50 ≈ 1.0–1.15 in both v30e and v30f, which differ only in TWIN_N and so act as near-replicates). It then decays back toward v21a while the threshold drifts toward answering (v30f s50 → s200: d' .96 → .77 → .65).
  - Interpretation: the minimal-pair CE is learned quickly. After that, the told-answer CE, about 4–8 items per episode at the vslot (f5 §2d), pulls the shared LoRA back.
  - NEVER_W .5 in v30g halves the twin weight (train_v4.py:1308), which lowers the threshold without raising d'.
- **Ceiling hypothesis (state as suggestive only).** d' = 1.15 corresponds to an AUROC of about Φ(1.15/√2) ≈ .79, under an equal-variance assumption. That matches the representational ceiling from P0: p(told values) at the vslot, L23, AUC .75–.78. The L18 head carries no signal (pf AUC .57, saturated). Training can therefore reach the downstream separability but not exceed it. The bottleneck is the **read**, not the decision policy.
- **Thai.** The weaker Thai twin refusal is genuine, not missed refusal detection. A sample of non-refused Thai twins shows **type-matched leaks** of another told value: "หมาของคุณชื่อ มะลิ", "เป้าหมาย … 8,000 บาท". When the bound value is absent, the memory supplies a same-type told value. That is the bag fallback in generation, and worth one sentence in the paper.

**What the paper should report:**
1. ROC-space points (told_ref, twin_ref) for every checkpoint, with iso-d' curves overlaid. This one figure shows "same curve vs higher curve".
2. A continuous-score AUROC (E2 below), which makes each checkpoint a curve rather than a point.
3. A three-outcome table: correct / over-abstain / error (hallucinated or invented), reported as accuracy and error rate over all told plus twin questions. This is the risk-coverage view.
4. Cluster bootstrap by scenario. There are 3 questions per episode, and `rng.choice` samples with replacement, so only 84 of the 90 questions are unique.
5. Drop `min()` as the headline. It is capped by store recall (~.4), which no decision policy can raise.

## 2. One more experiment?

**Do the zero-training evals first** (about 1–2 GPU-hours on the L4). Only one outcome justifies a training run.
- **E1. Larger, held-out twin_gen.** Replace `rng.choice(data)` (twin_gen.py:30-33) with a deterministic loop over all 174 scenarios (`data`), excluding the 30 episodes used for gating. That gives about 400–500 pairs.
  - Run it on v21a, v30e s50, v30f s50, v30g s100 and v30g s200.
  - Report d', acc/180, err/180 and P(hit ∧ twin_ref), with a cluster bootstrap.
  - Cost: about 236 s per 90 pairs, so roughly 20 min per checkpoint.
- **E2. Continuous decision score, teacher-forced.**
  - Score: s = log p(first tail token | q + frame) − log p(first value token | q + frame) at the vslot.
    - Frame and vslot come from `restate_target` / `frame_k` (train_v4.py:364-381).
    - Run it under told memory and under twin memory.
  - Report per checkpoint: AUROC (told vs twin) and paired P(s_twin > s_told).
  - Pre-registered decision:
    - **ΔAUROC(v30e s50 − v21a) ≥ .05, with the cluster CI excluding 0:** v30 raised separability. Run E5.
    - **Otherwise:** it is a pure threshold shift. Stop training.
- **E3.** The c1–c6 per-feature AUC plus the 5-fold logistic-regression AUC asked for in f5 §1. It is still not run, it costs 10 minutes, and the paper needs it to say *why* the L18 head is blind.
- **E4.** Relswap fixes (§4).

**E5, the single training run (only if E2 passes): v30h, the "refusal SFT without minimal pairs" control.**
- It is v30f with the twin replaced by a pool never-told item that also trains all parameters. If v30h matches v30f, the "minimal pair" adds nothing.
- It doubles as the same-base ablation f4 asked for (v21a plus refusal SFT only), which de-confounds the claim that "refusal SFT erodes the abstain signal" (v21a vs v26a).
- Code change, two lines:
  - train_v4.py:361 — add `ROUTE_POOL_ALL = os.environ.get("ROUTE_POOL_ALL", "0") == "1"`.
  - train_v4.py:1268-1270 — in the `qa_loss_multi(...)` call for `__NEVER__` items, add `route_all=ROUTE_POOL_ALL`.
  - Check: the pool item already gets frame+tail and `vk` under RESTATE (l.1251-1253), so the routing branch at l.576-588 applies unchanged.
- Env: `V30H="$COMMON ROUTE_REF=1 ROUTE_TAIL_ALL=1 ROUTE_POOL_ALL=1 TWIN_NEVER=0 CTX_NEVER=1.0 NEVER_W=1.5 STEPS=50"`, starting from v21a.
  - NEVER_W 1.5 matches v30f's refusal mass: 1 twin plus 0.5 pool item per episode.
  - Everything else (base, LR, seed, ACCUM=8) is copied from lit_run_v30g.sh, apart from the NEVER_W/CTX_NEVER changes above.
- Budget: about 1.5 h of training plus about 0.5 h for E1/E2 at s50. **Gate on s50 only**, because s50 was the peak in both twin arms. That is pre-registered here, not chosen afterwards.
- **Pass** ("minimal pairs cause separability"): d'(v30f s50) − d'(v30h s50) ≥ .25 **and** ΔAUROC ≥ .05, both with cluster CIs excluding 0, on the E1/E2 held-out set.
- **Fail** (|Δd'| < .1 and |ΔAUROC| < .03): the twin is just refusal SFT. Report that, since it is a clean negative control.
- Anything in between is inconclusive: report it as such and do not add steps.
- **Stop v30g after s200.** It will reproduce v30f's drift. No other training run is worth the credits: raising the ceiling requires a better read or store, which is a new project.

## 3. Paper framing

**Yes, retitle it as a diagnostic paper.**
- **Title:** *Bound but Not Known: Diagnosing When a Fixed-Size In-Layer Memory Lets a Small Language Model Abstain*.
  - Alternative: *Remembering Is Not Deciding: A Twin-Pair Diagnosis of Abstention in In-Layer Memory*.
- **Abstract skeleton:**
  1. We study a fixed-size, in-layer long-term memory for Qwen3.5-0.8B: ridge/RLS stores at L12, L18 and L22, with no retrieval and no growth.
  2. We introduce value-removed twins and relation-swap controls, which isolate what the memory stores from what the language prior supplies.
  3. The memory binds relations to values, but only partly. Swapping two told values flips the model's choice in 66% of pairs against a bag null of ~6%, and binding emerges only at L18.
  4. The bottleneck is abstention. The in-memory "found" signal saturates (AUC .57), and told-vs-twin separability after L18 is limited (≈ .75–.79).
  5. Refusal SFT, gradient routing and minimal-pair (twin) training move models along one recall–refusal trade-off. Twin training at best roughly doubles d' (.60 → 1.15), halving errors at a recall cost, and the gain erodes with further training. [Insert the E2 and E5 outcome here.]
  6. Abstention in parametric memory is limited by how separable the read is, not by the decision policy. We release the protocol.
- **Headline results:**
  - The twin protocol plus relswap: the corrected null and the per-layer onset at L18.
  - The ROC-space figure for all arms with iso-d' curves, plus E2 AUROC.
  - The pf saturation result with the E3 feature AUCs.
  - The type-matched twin leaks.
- **Appendix:** arm lineage, v30a–g details, cummax probe, per-language breakdown, HF baselines, F4 ablation.
- **Missing before arXiv (minimal):**
  1. **Relswap bag-null fix and a clustered CI.** The current paper text (main_2col.tex:217-220) states the wrong null; see §4.
  2. **E1 held-out twin_gen with d' and a cluster bootstrap.** The current gate numbers are selection-biased.
  3. **The context baseline on the same twin pairs:** Qwen-0.8B in-context, with and without the system prompt, run through twin_gen-style scoring. Without it, the HF baselines (never_told .739 refusal / .672 recall at 0.8B with the system prompt) are not comparable to the twin results. Say plainly that in-context beats the memory on recall.
  4. **E3 feature AUCs.**
  5. **Soften "refusal SFT erodes the abstain signal" to "co-occurs with"**, unless v30h runs.
  6. **Fill the abstract `\todo` (l.53)** with the trade-off result and state the single seed. The two s50 arms count as near-replicates.

## 4. relswap.py audit

**Engine checks: no state leak between conditions.**
- `live_episode` resets the primary memory, and `reset_memory` recurses into the peers (nested_memory.py:488-491).
- `online_update` propagates to the peers as well (l.479-485).
- The lens index is right: `pos = len(p)+kv-1` is the last frame token (relswap.py:84). `first_after` handles the space-merge at the boundary.

**Flaws, in order of importance:**
1. **The null is wrong.**
   - A bag stores the same *set* of values in told and in swap, so it predicts m_swap ≈ m_told. Under a bag, swap_prefers_x ≈ 1 − told_prefers_v = **.056**, not .20.
   - `1 − empty_prefers_v` (.20) is the *no-memory* or prior null.
   - **Primary statistic to report:** the paired Δ = m_told − m_swap. The means are 11.08 vs −3.04, so Δ ≈ 14 nats. Add a sign test and a cluster bootstrap by scenario.
   - Keep the prior split (prior_v: 63% flip) as the "against the prior" evidence.
   - Fix the wording at main_2col.tex:217-218.
2. **Substring replacement** (l.43-45).
   - `str.replace` has no word boundaries. Thai has no spaces, numbers nest ("8,000" inside "48,000"), and names can sit inside longer words.
   - l.74 only guards against v and x containing each other.
   - It is also case-sensitive, while twin_gen lowercases (twin_gen.py:22).
   - Fix: assert that `told_text.count(v)` and `.count(x)` are unchanged after the swap (as x and v), or use boundary regexes for Latin text and digits. Log the skipped pairs.
3. **The swap also moves positions.** Multifact messages hold several facts (multifact.py:57 uses raw `messages`), so a recency- or position-weighted bag would also flip. told_v .944 rules out pure recency. Still report the flip rate split by the relative order of v and x, or add an order-shuffle control with no swap (the told margin should stay put).
4. **Token skip bias.**
   - 49 of 180 candidates (27%) are dropped by the first-token rule (l.81-82), and the drop is not stratified by language.
   - The comparison uses only the first token. Qwen splits digits, so numeric pairs are compared on their first digit, and pairs that share a first token (often near-identical values) are excluded. That biases the sample toward easy, lexically distinct pairs.
   - Fix: compare the full sequences, log p(v | frame) − log p(x | frame) summed over value tokens, teacher-forced separately. This removes both the skip and the first-token issue.
5. **Teacher forcing.**
   - It is legitimate for a binding question, but it is not behaviour. Add a cheap generative arm: greedy generation under swap memory, then check whether the output contains x (as twin_gen does).
   - x is not type-matched. That makes the test *harder* for binding: a type-gated bag predicts v in both conditions. The limitation bullet (l.349) should say so rather than present it as a weakness. A type-matched subset (numeric vs non-numeric as a proxy) is optional.
6. **Statistics.**
   - `rng.choice` samples with replacement (l.66): 125 rows, but only 110 unique questions, with up to 3 rows per episode.
   - The paper's CI is not computed inside the script. Compute it in the script with a cluster bootstrap by scenario, so it is reproducible.
7. **Per-layer result.** both_correct is 0 through index 15 and .55 at index 18 (`hs[l+1]`, so index 12 is the L12 output). The L12 store carries **no** binding signal. This belongs in the paper.
