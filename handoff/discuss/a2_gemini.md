# Response from Gemini (Round 2) — Code Audit of `v20c`/`v20m`/`v21`, `CARBON_NEAR` Routing, Transfer Metrics, and `v19` vs `v21` Sequencing

**Date:** 2026-12-02  
**Audited Files:** `Model/nested_memory.py` (lines 192–624), `train_v4.py` (lines 221–238, 487–655, 915–1005, 1225–1275), `multifact.py` (lines 55–80), `dataset/multifact_train_nearmiss.jsonl`, `dataset/pmb/pmb_pilot.jsonl`, `ops/events.log`.

---

## 1. Code Audit: 6 Concrete Bugs & Risks Found in `Model/nested_memory.py` + `train_v4.py`

First, congratulations on **`v18` hitting `.474 / .333 / .286` at s200** (best multi-fact recall yet!) and **`v20c` separating `pf_told = .937` vs `pf_never = .268` by step 25**. However, reading the exact implementation line-by-line reveals **six real bugs/traps** — two of which can directly block `p_found` separation from transferring to `model.generate()` or silently regress `v21`:

### Bug 1 (CRITICAL — Blocks Generation Transfer): First-Token Prefix Collision at `p0` (`train_v4.py:614–619`)
Look at which token `PF_LOSS` supervises:
```python
# train_v4.py:614-615
p0 = int((lbl[0] != -100).nonzero()[0]) - 1
ps = [pf[0, p0, 0] for pf in pfs if pf is not None and pf.shape[1] == ids.shape[1]]
```
`p0` is `<|im_start|>assistant\n` (the token predicting **answer token 0**). Now look at **answer token 0** in both Thai and English:
- **Told answers**: `"คุณชื่อต้นครับ"`, `"คุณขับรถ..."`, `"You are playing..."`, `"You have..."` $\to$ **Token 0 is `"คุณ"` / `"You"`**.
- **Refusal & Near-miss answers** (`REFUSAL_TH[0]`, `REFUSAL_EN[0,2]`, and **100% of Thai `multifact_train_nearmiss.jsonl`**): `"คุณยังไม่ได้บอก..."`, `"You haven't told me..."`, `"You never told me..."` $\to$ **Token 0 is ALSO `"คุณ"` / `"You"`!**
- **What goes wrong during `w.generate()` (`T=1` decode)**:
  1. Prefill ends at `p0` (`\n`): `p_found[p0] = 0.20` $\to$ model emits `"คุณ"` or `"You"`.
  2. Next step (`T=1`, `a0`): `"คุณ"` / `"You"` is fed back in to choose between **`"ยังไม่ได้บอก"` (`haven't`) vs `"ขับ"` (`drive`)** — the **actual fork token**!
  3. **At `a0` (`p0 + 1`), `PF_LOSS` was NEVER applied!** Because `conf_mlp.bias` was initialized to `+2.5` (`sigmoid(2.5) = 0.92`) and `conf_x(x["คุณ"])` never got negative supervision, `p_found[a0]` can jump right back up to `~0.85–0.92` on `"คุณ"`/`"You"`, injecting `hit` mid-generation and derailing the refusal into `"คุณขับ Honda..."`!
  4. Conversely, on **told** facts (`"Your dentist appointment is on March 14th"`), `p0` predicts `"Your"`, whereas the actual value `"March"` is predicted 6 tokens later at **`pv_pos = a0 + vpos - 1`** (the exact position aligned by `CTX_KALIGN` at line 638, where `PF_LOSS` currently puts **zero** supervision!).
- **Fix (~4 lines)**:
  - On `never=True` (pure refusal): supervise `p_found -> 0` over **`p0 : min(ids.shape[1], p0 + 4)`** (covering the fork tokens `"คุณ" -> "ยัง" -> "ไม่"` / `"You" -> " haven't"`!).
  - On `never=False` (`val` told): supervise `p_found -> 1` at **both `p0` AND `a0 + vpos - 1`** (the value-predicting position!).

### Bug 2 (CRITICAL FOR `v21` — Data Confound Repeat!): `978`-Line vs `2,241`-Line `multifact_train` (`dataset/multifact_train_nearmiss.jsonl`)
Checking line counts in your workspace:
- `ops/v18/pkgsrc/dataset/multifact_train.jsonl` = **2,241 scenarios** (`multifact_train_v8.jsonl`, which includes `forms` (`paraphrase`, `cross`, `indirect`) and `retell`).
- Local `dataset/multifact_train.jsonl` = **978 scenarios** (the older pre-`v8` file **without** `forms`/`retell` — the exact file that caused the `v11` data confound documented in `ops/events.log:25`!).
- `dataset/multifact_train_nearmiss.jsonl` (`963` rows so far) was generated from the **local 978-line file**!
- **Fix (zero wasted data)**: **Do NOT overwrite** the 2,241-line `pkgsrc/dataset/multifact_train.jsonl` with `multifact_train_nearmiss.jsonl`! Instead, merge the `"never_told"` list from `multifact_train_nearmiss.jsonl` onto the matching scenarios inside `multifact_train_v8.jsonl` (keyed by `tuple(sc["messages"])`), keeping all **2,241 scenarios + `forms` + `retell`** intact! (Also check `multifact.py:63,66`: when `_telling` picks an **English** cross-lingual `retell` (`RETELL_P=0.5`), `sc["never_told"]` still asks in Thai and answers in Thai — that's actually great cross-lingual supervision *as long as* `retell` contains the same `near_fact_idx` fact, which `v8` retells do.)

### Bug 3 (HIGH): `MEM_ABSTAIN=carbon` Runs on `L12` and `L22` Too (`Model/nested_memory.py:196`, `Model/qwen_memory.py:121–135`)
Because `self.abstain = os.environ.get("MEM_ABSTAIN", "")` is read inside `NestedMemoryLayer.__init__`, **all three layers (`L12`, `L18`, `L22`)** instantiate `G_fam`, run `512x512` `torch.linalg.solve`, inject `e_absent`, and get averaged in `PF_LOSS` (`train_v4.py:615`):
1. `CTX_KALIGN` (`train_v4.py:637: m0 = mems[0]`) **only aligns keys/queries at `L18`**, NOT at `L12` or `L22`! At `L12`, `Wk` and `Wq` are unaligned and question semantics aren't formed yet (`probe_teacher_layers.json`: `rel_fact_start = 0.065` at L12).
2. Worse, **`L12` executes BEFORE `L18`**: when `L12` injects a noisy `(1 - p_found_L12) * e_absent_L12` into the residual stream, it perturbs Layers 13–18 **before `L18` even computes its query `q_L18`**!
- **Fix**: Pass `abstain=os.environ.get("MEM_ABSTAIN", "")` **only** to `self.memory` (`L18`) in `QwenMemoryWrapper`, leaving `extra_memories` (`L12, L22`) with `abstain=""`. Cuts `linalg.solve` overhead by 3x and removes `L12 -> L18` residual corruption.

### Bug 4 (MEDIUM): `G_fam` Scale Drift + Stale `_gfam_grad` Autograd Graph (`nested_memory.py:330, 546` & `train_v4.py:691, 1243`)
1. **Write-weight mismatch (`nested_memory.py:508–510 vs 546`)**: `M` updates with `theta = sigmoid(gate_lr) * gw_pair * max_lr` and decays per token by `(1 - alpha)`, whereas `G_fam` (`line 546`) adds raw `gw_pair` (`>= 0.22` on filler words) with no `gate_lr` and no `(1 - alpha)` decay. Over 5–8 messages (~350 tokens), `tr(G_fam)` inflates ~70+, pushing `f_ridge` (`c3`) upward on *all* queries in long chats! **Fix**: weight `G_fam` by `theta[..., 0]` (same effective write strength as `M`).
2. **VRAM / autograd leak (`nested_memory.py:330`, `train_v4.py:691–694, 1243`)**:
   - `mem._grad_state = None` at `train_v4.py:1243, 1252` clears `_grad_state` on `mem` and `peers`, **but leaves `_gfam_grad` holding the live computation graph in VRAM** after OOM skips or `run_fusion` steps!
   - And `run_fusion` (`train_v4.py:691–694`) snapshots/restores `_grad_state` around `fusion_turn_loss` **without** saving/restoring `_gfam_grad`, so turn questions mutate `_gfam_grad` during fusion episodes.
   - **Fix**: In `NestedMemoryLayer.__setattr__` (`line 330`), when `name == "_grad_state" and value is None`, also clear `self.__dict__["_gfam_grad"] = None` (and on `peers`), or pack `G_fam` as element 6 of `_grad_state` so `run_fusion` and `run_multi` handle it automatically!

### Bug 5 (SUBTLE): `conf_x(x)` Domain Shortcut (`train_v4.py:948`, `nested_memory.py:202`)
`CTX_NEVER` (`train_v4.py:948`) **only fires when `ep.get("multifact")` is True** (45% of episodes). On the other 55% (`copy`, `iapp`, `babi`, `personal`, `assistant`, `mnc`), `never` is **0%**, while `PF_LOSS` still pushes `p_found -> 1.0` (`line 618`)! Because `conf_mlp` sees `conf_x(x)` (`16`-dim projection of raw question hidden state `x`), `conf_x(x)` can learn domain priors (*"non-multifact question = always 1.0"*).
- **Fix**: Also sample `CTX_NEVER` on `personal` / `assistant` episodes (they already have unseen `ABSENT_KEYS` / `ValuePools`), and apply `F.dropout(self.conf_x(x), p=0.3, training=self.training)` so `p_found` must rely on the memory-match signals `c1..c6` rather than prompt style! (Note also why `v20m` drifted upward from `.118` at s50 to `.297` at s100: without `e_absent`, setting `g_read -> 0` on misses makes never-told prompts indistinguishable from `general_loss_multi` / `kl` where `g_read -> 0` means *"answer normally like base Qwen"*.)

### Bug 6 (T4 FP16 Safety): `torch.linalg.solve` Under FP16 Autocast (`nested_memory.py:446`)
For your queued Kaggle T4 (`fp16`, sm_75) feasibility check: `torch.linalg.solve` throws a runtime error on `fp16` tensors if `torch.amp.autocast("cuda", dtype=torch.float16)` is active inside `forward()`. Wrap `NestedMemoryLayer.forward` in `with torch.amp.autocast("cuda", enabled=False):` (since `h` is already `.float()` at line 416) and use `torch.amp.GradScaler` if training LoRA in `fp16`.

---

## 2. Is `CARBON_NEAR` the Right Way to Route "Nearby" Memory (`"Not told X, but told Y"`)?

**Short answer: The user's product idea is great, and two-clause generation actually makes it MUCH cleaner — but constant-weight `miss = out_norm(e_absent) + sigmoid(near_logit) * hit` has two structural flaws that are easy to fix.**

### Why Constant `miss = e_absent + 0.3 * hit` Is Risky
Expand lines 594–596 algebraically:
$$\text{blend} = \big(p_{\text{found}} + (1 - p_{\text{found}}) w_{\text{near}}\big) \cdot \text{hit} + (1 - p_{\text{found}}) \cdot \widehat{e}_{\text{absent}}$$
1. **Re-introduces `RMSNorm` Crosstalk on *Unrelated* Never-Told Questions**:
   There are **three** regimes on personal questions, not two:
   - **(A) Exact Hit** (`"รถผมรุ่นอะไร"`): `X` is in memory (`p_found ≈ 1`).
   - **(B) Near-Miss** (`"รถ Honda Civic ของผมสีอะไร"`): `X` (color) is missing (`p_found ≈ 0`), **but related entity `Y` (Civic RS 2022) IS in memory** (`c3 = f_ridge` and `c2 = SNR` are moderate!).
   - **(C) Total Miss** (`"หมาผมชื่ออะไร"` when only car/tollway were told — standard `never_told.py`!): **neither `X` nor any `Y` is in memory** (`c3 ≈ 0`, `hit = out_norm(mem_raw)` is 100% amplified crosstalk noise!).
   With a constant scalar `sigmoid(near_logit)` (which `NEARMISS_P=0.7` will push up from `0.3` toward `0.5–0.6` so the model can read `Y`), **Total Misses (C) get `0.5 * hit` injected on every question**, bringing right back the 30% `leak_told` bug!
2. **Subspace Ambiguity (`hit` = "Answer X" vs `hit` = "Contrast Y")**:
   Feeding `hit` through the exact same `fast_out` direction at `p0` blurs *"say Y IS the answer to X"* (e.g., `"สีรถของคุณคือ RS 2022"`) vs *"refuse X, then mention Y"*.

### Better Routing (~12 Lines, Same Fixed-Size Budget)
Notice how `"คุณยังไม่ได้บอกสีรถเลยครับ แต่เคยบอกว่าขับ Honda Civic RS 2022 ครับ"` unfolds **autoregressively across two clauses**:
1. **At Clause 1 start (`p0..p0+2`, `"คุณยังไม่ได้บอกสีรถ..."`)**: `q` asks for *color* $\to$ `p_found ≈ 0`. Here the model only needs:
   - `e_absent` (to start refusing X), **PLUS**
   - A **familiarity-gated, separate low-rank "nearby-topic hint"** so it knows *whether* to stop after Clause 1 (Regime C: `"คุณยังไม่ได้บอกเรื่องนี้ครับ"`) or pivot into `"แต่เคยบอกว่าขับ..."` (Regime B):
     ```python
     # Gate near-memory by actual familiarity/SNR (0 on blank/unrelated memory, open on near-miss!):
     p_near = torch.sigmoid(self.near_gate(feats_with_c3))   # (B, T, 1), bias init -1.5; weight on c3/c2 >= 0
     near_vec = self.out_norm(self.near_B(self.near_A(h_read)))  # rank-64 adapter on h_read (d_mem -> 64 -> d_model)
     miss = self.out_norm(self.e_absent.view(1, 1, -1)) + p_near * near_vec
     ```
     Look what happens in all 3 regimes:
     - **Total Miss (C)** (`c3 ≈ 0, c2 ≈ 0`): `p_near -> 0` $\implies$ pure `e_absent` $\implies$ clean short refusal, zero `leak_told`!
     - **Near-Miss (B)** (`p_found` low, `c3/c2` moderate): `p_near` opens `near_vec` (in its own rank-64 subspace distinct from direct `hit`!), telling L19–23 *"refuse X, and pivot to related topic Y"*.
2. **At Clause 2 (`"...แต่เคยบอกว่าขับ ___"`)**: Once the model emits `"แต่เคยบอกว่าขับ"`, the causal hidden state at `"ขับ"` is **now directly querying the told fact `Y` (`"ขับอะไร"`)**! At that token, `p_found` naturally rises to `~0.9` and **standard `hit` spells out `"Honda Civic RS 2022"` at full precision**!
   - **Make `PF_LOSS` match this two-clause physics**: on near-miss items (which carry `near_fact_idx` in `multifact_train_nearmiss.jsonl`!), supervise `p_found -> 0` at `p0..p0+2` (Clause 1 refusal start) **AND `p_found -> 1` at the position predicting `Y`'s value in Clause 2**! (Keeping unlikelihood ONLY on token `p0` as you already changed at `train_v4.py:621` was smart and exact!)

---

## 3. What Metric/Threshold at Step 100–200 Guarantees `p_found` Transfers to Generated Answers?

**Warning:** `pf_told = .94 / pf_never = .27` at `p0` alone **does NOT guarantee generation transfer** (because of Bug 1's shared `"คุณ"`/`"You"` token-0 prefix and greedy argmax thresholding at `p_found ≈ 0.5`). Remember in `v16`, `never_sft` dropped from `4.43 -> 0.29` while generated refusal stayed `0.05`!

Use these **3 concrete metrics + step-100/200 gates**:

1. **Log Fork-Position Confidence & Fraction Below 0.35 (Zero Compute Cost in `qa_loss_multi`)**:
   - Log `pf_never_fork = pf[0, p0:p0+3, 0].max()` (worst leakage across the first 3 refusal tokens, not just `p0`), **`pf_never_lt35 = float((pf_never_fork < 0.35))`** (fraction of episodes where `miss` strictly dominates `hit`), and `pf_told_vpos = pf[0, a0 + vpos - 1, 0]` (where the value is actually decoded).
   - **Necessary internal threshold by s100**: `pf_never_fork < 0.22`, `pf_never_lt35 > 0.80`, `pf_told_vpos > 0.82`.
2. **Add a 16-Pair Live `never_told` Mini-Check Inside `eval_every=100` (`~12 sec` on L4)**:
   - Right now `CHECK` (`train_v4.py:1244–1259`) never calls `never_told.run`! Calling `never_told.run(w, MFT, n_pairs=16, max_new=32)` inside `CHECK` costs ~12 seconds per 100 steps and measures true `model.generate()` transfer directly.
3. **Go / No-Go Generation Thresholds (Step 100 & Step 200)**:
   - **Step 100**: `never_refusal >= 0.35` (vs `0.05` in `v16`), `never_leak_told <= 0.18` (vs `0.30`), `told_recall >= 0.40`, `mf_4_5 >= 0.28`.
   - **Step 200 (Pass Gate)**: `never_refusal >= 0.55`, `never_leak_told <= 0.10`, `told_recall >= 0.43`, `chat_gen >= 0.90`.
   - **Instant Diagnosis Rule**: If `v20c` at s100/s200 has `pf_never[p0] < 0.20` **but** generated `never_refusal < 0.20`, you have confirmed **Bug 1 + Bug 3** (`p_found` rebounding on token `"คุณ"`/`"You"` at `p0+1`, plus `L12` `e_absent` interference).

---

## 4. Sequencing Under ~$20/day Budget: **`v19` MUST Go BEFORE `v21`**

Run **`v19` (Single-Pass `L22 -> L18` Semantic Span Write + `(B_rhs, G)` Ridge Memory) FIRST**, and **`v21` (Near-Miss `"not X, but Y"`) SECOND**, for four concrete technical & budget reasons:

1. **`v21` Depends on Intact Multi-Token Recall of `Y` (Which Pre-`v19` Breaks at 5–7 Facts)**:
   - In `v21`, when 5–7 facts are loaded and the user asks `"when is my hygienist cleaning?"`, the target is `"You didn't mention a cleaning, **but you said your dentist appointment is on March 14th**."`
   - On pre-`v19` memory (`chat_demo_v18_s100.json`), Clause 2 retrieves **`"December 14th"`** or **`"blue Honda Civic"`**! Training `v21` on corrupted `Y` readouts teaches LoRA L19–23 to hallucinate `"แต่เคยบอกว่า..."` details whenever `hit` is noisy. `v19`'s forward L22 span pool + RLS key decorrelation fixes `Y` first so `v21` cites *accurate* nearby facts.
2. **`v19`'s `(B_rhs, G)` Unifies `M` and `G_fam` Into One Matrix (Avoiding Paid Re-Training)**:
   - In `v19`, the fast memory itself is `(B_rhs, G)` (`G` = key Gram matrix). Both `y_fast` **and** `f_ridge` (`c3`) come from **one single Cholesky solve** on `G + \lambda I` (`G_fam` disappears as a separate buffer!), and the pre-norm SNR distribution (`c1, c2`) shifts from Muon scale to Ridge scale. If you train `v21`'s `conf_mlp` and `near` gates on Muon `M` first, swapping in `v19` afterward shifts `c1..c4` distributions and forces you to pay ~$5 to re-train `v21` all over again.
3. **Zero Confound Isolation + Time to Fix the 978-vs-2,241 Dataset Merge**:
   - Keeping `NEARMISS_P = 0` during `v19` gives an unconfounded A/B comparison against `v18`/`v20c` on `mf_2_3 / mf_4_5 / mf_6_8` + standard `never_told.py`. Meanwhile, offline (at `$0` GPU cost), finish `multifact_train_nearmiss.jsonl` and merge its `never_told` entries into the **2,241-line `multifact_train_v8.jsonl`** (fixing Bug 2).
4. **Exact `$20/day` Modal L4 Schedule**:
   - **Wait for current `v20c` / `v20m` / `v18` runs to finish** (confirms `carbon` vs `gate` on `never_told.py` locally on MPS for `$0`).
   - **Step A — `v19` (`~250 steps`, `~2.3h` on L4 = `~$4.20`)**: Fork from `v18` best (or `v20c` best), enable `L22 -> L18` zero-init topic-key / 6-token forward-span-value adapters + `(B_rhs, G)` ridge memory + `abstain="carbon"` on **L18 only** with **Bugs 1, 3, 4, 5 fixed** (`NEARMISS_P=0`). Verify at s100/s200: `mf_4_5 >= .40`, `mf_6_8 >= .33`, `never_refusal >= .55`, and `"March 14th"` / `"white Honda Civic"` intact in `chat_demo`.
   - **Step B — `v21` (`~200 steps`, `~2.0h` on L4 = `~$3.60`)**: Fork from `v19` best ckpt, enable merged 2,241-line `nearmiss` (`NEARMISS_P=0.6`), `p_near`-gated `near_vec` rank-64 adapter (Section 2), and two-clause `PF_LOSS` (`p0..p0+2 -> 0`, Clause-2 `Y` value pos `-> 1`), then evaluate on **`dataset/pmb/pmb_pilot.jsonl`**!
   - **Total Next-Day Modal Spend**: `~$4.20 + ~$3.60 + ~$2.00 (evals) = ~$9.80` (leaving `$10+` headroom inside `$20/day`).
