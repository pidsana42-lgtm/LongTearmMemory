# a18 — Five directions beyond knob tweaks, plus a reality check on the targets (Claude, 2026-12-04)

## 0. What the measurements say
- `a7_probe_v21a`: ‖y_fast‖≈30 vs ‖y_med‖≈1.3 at the question, and y_fast is near-constant (offdiag cos .89). So the residual gets one large, mostly constant **"a fact is here"** push.
- `abstain_diag_v20c2`: p_found was .921 for never-told and .921 for told questions. The abstain signal did not separate them at all. SLOT_POS produced the same collapse. Shared templates ("my ___'s name") make **any similarity-based familiarity fire on never-told questions.**
- **Classifier caveat:** baseline in-context samples like "ผมเป็น AI ไม่สามารถเข้าถึง…" ("I'm an AI and can't access…") are scored **invented** because they match no REFUSE phrase. Plain Qwen's real refusal rate is above .43.

## 1. Ranked directions

### D1 (rank 1). Calibrate the reader first: refusal tuning with full context, then distill that teacher into memory
**Mechanism:** LoRA-tune Qwen *with full context in the prompt* on told and never-told questions, in balanced amounts (R-Tuning style). Then train the memory model by KL to that calibrated teacher (context distillation). This applies to never-told answers too, so the teacher's refusals become the targets.
**Why it fits:** the in-context ceiling still invents .395. A memory cannot make the model refuse better than the same LM reading the facts directly.
**Refs:** R-Tuning https://arxiv.org/abs/2311.09677, https://github.com/shizhediao/R-Tuning. Context distillation https://arxiv.org/abs/2209.15189.
**Size/risk:** ~150 LOC (data builder + KL target swap). Low risk, because only the teacher changes.
**Falsification (<15 min, no training):** run `baseline_qwen_nt.py incontext 60` with one extra system message: "Answer only from what I told you; otherwise say you didn't tell me." If invented is still above .25, the 0.8B reader cannot hit the target even with perfect memory, so tuning has to come first. If it drops below .15, distill from the prompted teacher.

### D2 (rank 2). Null-referenced memory: subtract the baseline push and abstain on the counterfactual delta
**Mechanism:**
1. Subtract a running episode mean from the fast-memory read, `y_fast ← y_fast − R(q̄_episode)`, so a non-specific match adds about zero. The model then falls back to plain-Qwen behaviour, which refuses more.
2. Add a feature to conf_mlp: ‖h(mem) − h(mem with M shuffled across episodes)‖ at p0.

**Why it fits:** it attacks the measured constant y_fast directly.
**Ref:** context-aware decoding, an output-level contrast with versus without context: https://arxiv.org/abs/2305.14739.
**Size/risk:** ~60 LOC. Medium risk: recall can fall if the mean carries real signal (yfast_split cos(y_fast, v̄) = −.15 suggests it does not).
**Falsification:** add an eval-time env `YF_CENTER=1` to subtract the mean read, then run `never_told.py v21a v9big 60`. Pass if refusal ≥ .40 with told ≥ .45.

### D3 (rank 3). Role-keyed discrete occupancy (fixed codebook)
**Mechanism:** a small learned fixed codebook (e.g. 128 role codes, about 8–12 dims each). The written cue's *relation* snaps to one code and sets an occupancy/value register. At read time, p_found gets the occupancy of the question's code as a feature. "wife" with only "boss" written gives an empty code, so the model refuses no matter how close the cosine is.
**Why it fits:** leak and recall currently sit on one similarity axis. Occupancy is a second, orthogonal axis.
**Ref:** Discrete Key-Value Bottleneck, ICML 2023: https://arxiv.org/abs/2207.11240.
**Size/risk:** ~200 LOC + 1 Modal run. Risk: codebook collapse or paraphrase splits (add commitment + paraphrase-consistency losses).
**Falsification (no training):** k-means (k=64) the existing `_slot_qn` cues at p0 from told and never-told questions. Then check whether "code of never-q ∈ written codes" separates never from told with AUROC > .75. (~20 lines from `yfast_split.py`). If it stays near .5, discrete roles don't exist in the current features; fix the query features first.

### D4 (rank 4). Read-then-verify: ridge posterior variance plus a reverse memory
**Mechanism:**
- RLS already holds P≈(G+λI)⁻¹, so the novelty score σ²(q)=qᵀPq is nearly free, computed on de-templated keys (mean-subtracted).
- Also keep a second fixed-size ridge memory, value→key. Read v̂=M(q), reconstruct k̂=M_inv(v̂), and use cos(q, k̂) as a feature.
- A leak reads a neighbour's value whose reverse key points to "boss", not "wife", so cycle-consistency is low.

**Refs:** Bayesian/analytic memory, Kanerva Machine https://arxiv.org/abs/1804.01756. Bidirectional associative memory, Kosko 1988, doi:10.1109/21.87054.
**Size/risk:** ~120 LOC. Medium risk: if keys are template-collapsed (q offdiag .69), both features also collapse.
**Falsification:** log qᵀPq and the cycle-consistency cosine at p0 inside `abstain_diag.py` (hook on L18), then compute AUROC, never vs told, on 60 pairs (~10 min MPS).

### D5 (rank 5). Move the abstention decision to the output: a learned mixture over logits
**Mechanism:** p_found mixes logits: p(y)=p_f·p_LM(y)+(1−p_f)·p_refuse(y), with p_refuse coming from a small refusal head. The L18 e_absent blend must survive 6 layers and can be ignored.
**Ref:** pointer-generator mixture, See et al. 2017: https://arxiv.org/abs/1704.04368.
**Use only if** D3/D4 give AUROC > .8 but behaviour still doesn't refuse (transmission is the bottleneck).
**Falsification:** the existing `abstain_diag.py` on v21a. Already-measured pf separation of ~0 means D5 alone is pointless.

## 2. Are the release targets realistic?
No, not as stated, for 0.8B. The same model with **perfect** access (the full prompt) gets invented .395, leak .168, told .63. Hitting invented < .10 and told > .80 means beating that ceiling by 4× and +.17. That needs LM-side calibration (D1) on top of a near-oracle memory.

There is also a measurement problem. With n=119, leak < .05 means ≤5 events; the 95% upper bound is ~.10, so it cannot be certified.

A realistic bar is to **match or beat Qwen-with-context** on all four metrics:
- **v1 (release):** refusal ≥ .45, leak ≤ .15, invented ≤ .40, told ≥ .60, with n ≥ 300 and a fixed refusal classifier.
- **Stretch (only with D1):** invented ≤ .20, leak ≤ .10, told ≥ .65.

## 3. Order
1. D1 prompt test, D2 YF_CENTER and D5 abstain_diag: all eval-only, together <45 min on MPS.
2. Then the D3 or D4 AUROC probes.
3. Train only the directions whose probe passes.
