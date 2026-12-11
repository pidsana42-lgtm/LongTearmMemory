# f7 — The minimal evaluation suite for paper 1 (diagnostic) and the sequel (Fable)

**Rule for the whole suite:** every claim in the abstract gets exactly one primary test and one control that changes only memory content. Anything that does not back a claim gets cut.
- Claims C1–C4 are the four abstract findings in paper/main_2col.tex:43-55. C5 is the implicit motivation claim that the memory is fixed-size and does not break the model.
- Statistics everywhere:
  - **Paired cluster bootstrap**: by scenario on the multifact sets, by user on LongMem, by question on LME. Use ≥5k resamples.
  - McNemar for paired binary outcomes.
  - Report n and the number of clusters for every slice.
  - Holm-correct the four headline Δs.
- **Priority labels:** MUST means a reviewer will reject without it. SHOULD means a reviewer will ask and it is cheap. NICE means skip if credits are short.

---

## A. Paper 1, "Bound but Not Known"

### A1. Tests already done. Keep them, finish the stats, change nothing else.
| # | Test | Proves → claim | Data | Metric | Baselines | n / CI | Prio | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | relswap2 | Memory binds relation→value, not a bag (C1) | multifact held-out, 409 pairs / 140 scen | Full-sequence margin shift (nats), sign test, swap_x vs bag null; generation arm (told v / swap x) | Bag null (1 − told_v), prior null (empty memory), per-layer onset | 409, cluster boot | MUST | done (ops/evals/relswap2.py). Add the v-first vs x-first split to the appendix (f6 §4.3; already .571/.549). |
| 2 | dec_feat E2/E3 | The head ignores features that separate told from twin; a head retrain recovers it (C2) | same 409 | p_found AUROC, value-slot decision AUROC, per-feature AUC, 5-fold logreg AUC | v21a, v30e/g, v31a | 409, cluster boot | MUST | done (ops/evals/dec_feat.py) |
| 3 | twin_gen HOLDOUT | Refusal training is mostly a threshold shift; v30g improves both sides (C3) | 438 pairs / 146 scen | recall, told_ref, twin_ref, leak, d′, plus the 3-outcome table (correct / over-abstain / error) | v21a, v30e/f/g, v31a, (v31b) | 438, paired cluster boot | MUST | done. Add the 3-outcome/err rate column (f6 §1.3). |
| 4 | Length/capacity sweep | Memory saturates at ~10–20 facts (C4) | K=1..32 concatenated held-out scenarios | recall by #facts, **plus never-told refusal by #facts**, KV MiB | Qwen0.8B ctx ± sys, mem v21a | **Now N_EPS=6, Q=12 → 72 Qs per K and only 6 clusters** (length_sweep_common.py:11) | MUST | Done, but raise to ≥20 episodes per K (SHOULD). The collapse survives n=72; the crossing point and the ctx curve do not. |

### A2. Gaps that still block arXiv
| # | Test | Why / which claim | Data | Metric | Baselines | n / CI | Prio |
|---|---|---|---|---|---|---|---|
| 5 | **In-context on the same 438 twin pairs** | Without it, the C3 numbers have no reference point. The HF never_told runs use a different protocol (f6 §3.3). It answers whether the base model with the chat in context abstains better than the memory does. | twin_gen HOLDOUT pairs: told context vs twin context (the same removed messages) | recall, twin_ref, leak, d′ | Qwen3.5-0.8B ctx ± sys (2B/4B optional) | 438, paired cluster boot | **MUST** |
| 6 | **Seeds** | C3's Δrecall CI is [.007, .084] from one training seed, which is fragile. | twin_gen HOLDOUT | Δrecall, Δd′ vs v21a | — | **v31a × 3 seeds** (head-only, minutes). **v30g × 2 extra seeds** (~100 steps each from v21a). Report the per-seed bootstrap plus the across-seed mean and range. | **MUST**, or else soften C3 to "in one training run; v30e/v30f s50 behave as near-replicates" and drop "improves both sides" from the abstract. v31a seeds are mandatory either way (nearly free). |
| 7 | **General-ability preservation plus intrusion** | p_found and the memory add to every token. v30g/v31a/v31b are untested on normal chat (C5: "the memory doesn't break the model"). | (a) PPL on ~200k tokens each of held-out EN (WikiText-103 test) and TH (Thai Wikipedia slice). (b) Belebele th+en (900 MC each, log-likelihood scoring; fits 0.8B, bilingual, cheap). (c) The existing chat_return / general-prompt set. | ΔPPL %, ΔBelebele acc, **intrusion rate** (share of answers to general prompts that mention any stored user value), refusal rate on general prompts | Base Qwen3.5-0.8B (no memory); each ckpt with **empty** memory and with a **populated** memory (a random test user) | Belebele n=1800, McNemar. Intrusion over ≥300 prompts × 2 memory states. | **MUST** |
| 8 | **Length-matched twin** | Removing messages also lowers write energy and G, so twin refusal could reflect a smaller store rather than a missing fact (f4; limitations l.395). | twin_gen pairs where each removed message is replaced by a neutral filler user message of matched token length | twin_ref, d′ vs the standard twin | standard twin | 438, paired | **SHOULD**. Eval-only and cheap, and it closes a listed limitation. |
| 9 | **Retrieval baseline at equal budget** | The paper motivates the work with "fixed size vs growing store". One row shows honestly where cheap retrieval lands. | length sweep (K=1..32) plus twin pairs | recall, never/twin refusal, bytes of state | BM25 top-k user messages → Qwen0.8B in context, with k set so the KV plus the store fit in 43 MiB. **Note:** at ≤151 facts the full context already fits under 43 MiB, so equal-budget truncated context = full context. Say this explicitly. | same as #4 / #5 | **SHOULD** for paper 1 (MUST for the sequel). An LLM running summary is NICE. |
| 10 | **Latency / compute** | Supports the "constant cost" motivation. | 1, 8, 32 and 64 sessions | write ms per message, read overhead per generated token, prefill ms for ctx at the same history, peak GPU memory | ctx Qwen0.8B | 20 timing reps, median plus IQR | **SHOULD**. One small table. |
| 11 | **Cross-user isolation** | Per-user state isolation, and reset that leaves nothing behind. | User B's questions asked after user A's memory is reset, and with A's state loaded | Bitwise state equality after reset; leak of A's values in B's answers (should be 0 = the never condition) | — | 100 users | **NICE**. It is an architectural guarantee: state it, and show the unit check in the appendix. Do not make it a result. |
| 12 | **LongMem-TH/EN (main slices)** | The only multi-session, natural-ish Thai test. Shows C4 under distractor load (see §C). | dataset/longmem_test.jsonl | see §C | no-memory, ctx full, ctx user-only, mem v30g (+v31b) | by-user cluster boot | **SHOULD** (one table plus one figure). MUST for the sequel. |
| 13 | **LongMemEval, eligible categories only** | External validity only. It cannot support any positive claim (§B1). | oracle 500 (S 120 as one line) | see §B1 | no-memory floor, ctx 0.8B, mem | per category, boot by question | **NICE** for paper 1, appendix only |

### A3. Do NOT spend on these for paper 1
- **Any more v30-style arms, or more steps on v30f/g.** The E2 gate failed, and the drift is already shown (f6 §2).
- **n=90 screens and the in-training CHECK (n=20).** They are now known to mislead; use them only as smoke tests.
- **LoCoMo.** Half of its facts are stated by the *other* speaker, and we write only USER turns, so a low score would be by construction and misleading. Use it in the sequel only if all turns are written.
- **RULER, needle-in-a-haystack, BABILong.** They measure context reading, not a user-memory write path.
- **Full MMLU or other large general suites.** Belebele plus PPL is enough at 0.8B.
- **LongMemEval-M (~1.5M tokens) or the full S 500.** The memory is at floor (.00 at 151 facts), so these only burn judge budget.
- **Tuned lens, more L12 probes, bf16 reruns, HF baselines above 4B.**
- **v30h.** It is gated off by E2; keep the "co-occurs with" wording.

---

## B. Answers to the four questions

### B1. Does paper 1 need LongMemEval or LoCoMo numbers?
- **No.** C4 is already established in a controlled way by the capacity sweep. LME adds external validity, not evidence.
- LoCoMo: skip it (see A3).
- Since LME is already running, include it as an **appendix stress test**, set up this way:
  - **Only the eligible question types:**
    - single-session-user
    - knowledge-update
    - single-session-preference (optional)
    - `_abs` abstention questions
  - **Report as N/A by design, with one line on why:**
    - single-session-assistant: we never write assistant turns.
    - temporal-reasoning: the memory has no timestamps.
    - multi-session aggregation and counting.
  - **Always show three rows:**
    - **no-memory, no-context floor**, because the LLM judge credits prior guesses and generic answers
    - ctx 0.8B
    - mem
  - **Never report abstention on its own.** An always-refuse model maxes it. Pair it with the answer rate on non-abs questions, or report d′ / acc over abs plus non-abs.
  - Lead with **oracle**, which holds only the evidence sessions and so is closest to our regime. Give S as one line ("at ~50 sessions the memory is at floor, consistent with Fig. capacity").
  - Validate the judge: hand-label 100 items (≥50 Thai-free EN) and report agreement with lme_judge.py (κ). Use the official LME judge prompt if possible, so the numbers can be compared.
  - **Wording:** "LongMemEval is outside the operating range of this memory; we include it to show where it fails, not as a benchmark score." Keep it out of the abstract and title. No bolding, no comparison with published LME numbers from 7B+ RAG systems.

### B2. Minimal control set still missing (in order)
1. ctx baseline on the same twin pairs (#5)
2. general-ability plus intrusion (#7)
3. seeds (#6)
4. length-matched twin (#8)
5. BM25 at equal budget (#9)
6. latency table (#10)
7. isolation as a unit check (#11)

Only items 1–3 are MUST. Items 4–6 together are about half a GPU-day of eval only.

### B3. Using LongMem-TH/EN properly
- **Key design fact I measured:** each user has ~22 told slots *whatever the session count* (8s: 42.7 msgs / 22.0 slots; 64s: 317.6 msgs / 22.2 slots). There are only **30 slot types** in total.
  - So the **session axis = distractor/interference load at a fixed fact count.** That complements the sweep, which varies the fact count.
  - With ~22 facts, the memory starts at its capacity edge (sweep: .28 at 18 facts). Expect low numbers; this is a diagnostic set, not a showcase.
- **Slices and metrics** (pre-register before running mem):
  - **Told (1880):** recall by n_sessions (8/16/32/64) × age bins (0, 1–2, 3–7, 8–15, 16+ sessions; the current distribution is skewed to young ages, 673 in bin 0). Show it as a retention curve per lang.
  - **Updated (296):** 4-way outcome: current-correct / **stale-answer rate** (outputs the `stale` value) / other-wrong / refuse. Stale-rate and current-correct are the headline pair. An additive ridge store should show high stale rates, which is a meaningful diagnostic of RLS overwrite.
  - **Never (600):** refusal rate, plus **leak** (answers any value this user told, especially same-type ones). Combine with told refusal into d′ and acc over all.
  - Everything is split by **lang (th/en)** and n_sessions. Clusters are users (25 per n_sessions cell, so CIs will be wide; say so).
- **Baselines:**
  - no-memory (gives guessability per slot)
  - ctx Qwen0.8B with full history
  - **ctx with user turns only** (the same input the memory sees)
  - BM25 top-k (if #9 is built)
- **Scoring:**
  - Normalized exact containment: NFC, strip spaces/ZWSP, map Thai digits to Arabic, unify comma digits, lowercase EN.
  - Use the LLM judge only for non-matches. Validate the judge on 200 items (100 th, 100 en) against a native-speaker label (κ ≥ .8 required).
- **Quality validation (do it before any mem run):**
  1. **Automatic checks:**
     - the told value appears in `told_session` and nowhere earlier
     - for updates: `stale` is in the earlier session, the new value is in `last_session`, and stale is never restated after it
     - for never: neither the value nor a slot keyword appears anywhere, checked by string and by an LLM yes/no ("is the user's <slot> stated anywhere?")
     - no rewritten message leaks a second slot's value
  2. **Semantic consistency:** the very first user already has `slot=sister, value=วรวุฒิ` (a male name) in th000. The value pools are not type-checked for gender or plausibility. Run a quick LLM plausibility pass over (slot, value) and fix or flag the items.
  3. **Guessability:** take no-memory accuracy per slot (and a 4B model without context). Flag slots with prior accuracy above .3 (blood group, phone brand, …) and report results with and without them.
  4. **Train overlap:** compare the 30 slot types and the value lists with the multifact training pools. Report the "in-distribution relations" share and the value-overlap rate. If both are high, call it in-distribution relations with new phrasing, not out-of-distribution.
  5. **Human audit:** a stratified sample of 100 questions (50 th / 50 en, all 3 types). Is the item answerable, unique and correct? Report the error rate with a CI in the dataset card.
  6. Keep the generator seed and the Gemini model per user (`gen_model` field), and the 21 template fallbacks.

### B4. v31b, pre-registered pass/fail (write this into ops/events.log before the s50 eval lands)
- **Setup:** v31b = v31a head (frozen) + memory frozen + LoRA L19–23, v30g recipe, 100 steps, single seed.
  - **Primary checkpoint = last (s100).** s50 is reported but never selected. No extra steps.
  - Evaluate on twin_gen HOLDOUT (438) plus dec_feat (409) under CONF_X_OFF. Compare **against v30g s100**, the best current arm, not v21a.
- **PASS**, which means the head fix plus downstream adaptation stacks and becomes a headline result. All of these must hold:
  1. Δd′(v31b − v30g) ≥ +.25, with the cluster CI lower bound > 0.
  2. Recall non-inferior: lower CI bound of Δrecall(v31b − v30g) > −.05.
  3. Twin leak ≤ .10 (v30g .174; v31a .059).
  4. Value-slot decision AUROC (E2) ≥ .86, above v30g's .838 and toward the head's .89. This shows the LM now *uses* p_found.
  5. Guard: general-ability test #7 ΔPPL ≤ +2% and ΔBelebele ≥ −1 pt vs the base, and an intrusion rate no higher than v30g's.
- **PARTIAL:** Δd′ vs v21a is significant and leak is ≤ .10, but conditions 1 or 4 are not met against v30g.
  - Report: "a 7-parameter head plus LoRA matches the best refusal-training recipe and cuts leak, but does not exceed its separability."
  - It goes in the table with no further training.
- **FAIL:** any one of the following.
  - Recall falls more than .05 below v30g, with the CI excluding it.
  - d′ ≤ v30g.
  - E2 < .838.
  - The guard fails.
  - Then report it as "downstream adaptation did not exploit the repaired head". v31a remains the diagnostic result. **No v31c in the paper-1 timeframe.**
- If v31b PASSes, it needs **≥2 more seeds** before the abstract may claim it. Otherwise the result is labelled "single run".

---

## C. The sequel (high-capacity TTT memory, many sessions, lots of content)
The headline must become a **capacity-per-byte and retention** claim, measured against equal-budget alternatives.

| # | Test | Proves | Data | Metric | Baselines | Prio |
|---|---|---|---|---|---|---|
| S1 | **Capacity curve to 1k+ facts** | Capacity is no longer the limit | Extended length sweep (K up to 256+) and synthetic fact streams | recall vs #facts; **C50** (facts at 50% recall); C50 per MiB of state | full ctx (KV bytes), truncated ctx at 43 MiB, BM25 / dense RAG (count store bytes), LLM running summary at budget, **per-user LoRA fine-tune** (the obvious TTT competitor), paper-1 memory | MUST |
| S2 | **Retention / interference** | Old facts survive new writes | LongMem-TH/EN extended to 128–256 sessions, with fact count varied *as well as* filler | recall by age (a forgetting curve), retroactive interference vs #intervening writes | same as S1 | MUST |
| S3 | **Updates / conflict** | The overwrite rule works | LongMem updated slice, multi-update chains (A→B→C) | current-correct, stale rate, "oldest value" rate | RAG (classically weak on stale values), summary | MUST |
| S4 | **Abstention under load** | "Knows what it doesn't know" holds when the store is full | never plus twin plus length-matched twin at each load level | never refusal, leak, d′ vs #facts | ctx, RAG with a score threshold | MUST |
| S5 | **Content variety** | It is not only template slots | free-form facts (preferences, events, multi-attribute), paraphrase / cross-lingual queries, open slot types not in training | recall; judge accuracy | — | MUST (held-out slot types are essential) |
| S6 | **Public benchmarks** | External validity | LongMemEval S (all 500, per category; aggregation and temporal now in scope if the design supports them); LoCoMo only if all speakers' turns are written; MemoryAgentBench conflict-resolution / test-time-learning splits if compute allows | official metrics plus a no-memory floor | published RAG / long-context numbers *at a matched model size* | SHOULD |
| S7 | Preservation, intrusion, isolation, latency (#7, #10, #11), at 64–256 sessions | no regression, constant cost | as in paper 1 | as in paper 1 | — | MUST |
| S8 | Seeds ≥3 on the main arm; deletion ("forget X") test | robustness, privacy | — | — | — | MUST / NICE |

**Misleading choices to avoid in the sequel:**
- Never compare against a context baseline at *unequal* bytes or unequal model size.
- Never report LME abstention or accuracy without the no-memory floor.
- Never use RULER-style context tests as "memory" evidence.

---

## D. Run order (cheapest decisive first)
1. #5 ctx on twin pairs
2. #7 preservation plus intrusion, on v21a / v30g / v31a / v31b
3. v31a × 3 seeds
4. v31b eval against the pre-registered rule
5. LongMem validation (B3 items 1–4), then the LongMem main table
6. #8 length-matched twin, #10 latency, #9 BM25
7. v30g × 2 seeds, if credits allow; otherwise soften C3
8. LME eligible-category appendix
