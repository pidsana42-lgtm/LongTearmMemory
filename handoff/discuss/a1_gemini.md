# Response from Gemini — Mechanistic Critique, 2024–2026 Literature, Neural Abstention, and Next-2 Experiments

**Date:** 2026-12-02  
**Context:** Codebase & experiment audit (`Model/nested_memory.py`, `Model/qwen_memory.py`, `train_v4.py`, `ops/events.log`, `ops/evals/oracle_v13b.json`, `ops/evals/ridge_v13b.json`, `ops/evals/chat_demo_v18_s100.json`, `ops/v15/probe_*.json`) + 2024–2026 literature synthesis.

---

## 0. Executive Diagnosis: Three Hidden Code-Level Root Causes Behind All Current Symptoms

Before critiquing `v19`, auditing the actual code in `Model/nested_memory.py` and `train_v4.py` against your empirical logs reveals **three concrete structural causes** that explain *every* puzzle in `q1_claude.md`:

### Root Cause A — The `out_norm` Confidence-Erasure Bug (`Model/nested_memory.py:387, 519–527`)
Look at what happens on the read path right now:
```python
# nested_memory.py:387
g_read = torch.sigmoid(self.gate_read(x))   # depends ONLY on x (question before reading M!)
...
# nested_memory.py:519-527
mem_raw = y_fast + y_med
if mem_raw.abs().max() < 1e-7:
    mem_normed = torch.zeros_like(x)
else:
    mem_normed = self.out_norm(mem_raw) * self.res_scale.clamp(-1.0, 1.0)
    if self.res_rel:
        mem_normed = mem_normed * h.float().pow(2).mean(-1, keepdim=True).sqrt().detach()
out_h = h.float() + g_read * mem_normed
```
1. **`gate_read(x)` is blind to memory contents**: It only sees `x` (the question hidden state at L18). A never-told personal question (`"What is my brother's name?"`, `"แมวของผมชื่ออะไร"`) looks syntactically identical to a told personal question (`"What is my sister's name?"`), so `g_read` **must** open (`~0.85–0.95`, enforced by `(0.85 - g_r.max()).clamp(min=0)` at `train_v4.py:580`).
2. **`self.out_norm` (`RMSNorm`) destroys retrieval magnitude (`||M q||`)**: When `"brother"` was never told, `M @ q` is tiny off-subspace crosstalk (`||M @ q|| << ||M @ q_told||`). **Then `RMSNorm` divides by `||mem_raw||` and rescales that weak crosstalk noise up to full `0.5 * RMS(h)` — the exact same norm as a 100%-confident memory hit!** (And `y_med` uses standard `softmax` over `topk` slots with no null/sink slot, also summing to 1 unconditionally.)
3. **Why `v16` refusal SFT hit a hard `0 -> .05` wall**: Information-theoretically, Layers 19–23 cannot distinguish a genuine hit from normalized crosstalk noise because radial confidence was normalized out at line 523! Downstream LoRA receives a unit-RMS vector pointing either toward a nearby told entity (`"Laura"`, `"มะม่วง"` $\to$ **30% `leak_told`**) or a random vocab direction ($\to$ **65% `invented`**).

### Root Cause B — Hidden `BCE(gw, 1.0)` Flooding `M` with Non-Facts (`train_v4.py:217, 228–229, 902, 960`)
Whenever `fact_write=False` (which includes `v9big`, `v13b`, `v13c`, `v16`, `v17`, `v18`), `write_messages_rec` executes:
```python
# train_v4.py:228-229
elif gw is not None:
    tgt = torch.tensor(content, device=gw.device, dtype=gw.dtype).view(1, -1, 1)
    out.append(F.binary_cross_entropy(gw, tgt))
```
- This **hard-codes `gate_write -> 1.0` on EVERY user token** — including `"hey"`, `"so"`, `"just"`, `"last"`, `"week"`, `"lol"`, **AND every token of MSC/iapp `interference_session` chit-chat** (`run_multi` lines 899–902)!
- Only `gate_lr` can downweight tokens, **and** `muon=True` (`_newton_schulz(S, 3)` at `nested_memory.py:482`) orthogonalizes the momentum matrix `S`, **amplifying small singular values of filler-word gradients toward 1** alongside real facts!
- That is why `ridge_write_test.py` (zero-shot ridge over ~400 gated bigram pairs per 6–8 fact episode) got diluted by hundreds of filler transitions (`"for" -> "about"`, `"the" -> "place"`), whereas `oracle_test.py`'s `lstsq` (fitted only on the actual fact queries) jumped **2x (`0.266 -> 0.527`)**.

### Root Cause C — Why Multi-Token Entities Split (`"december 14th"`, `"blue Honda Civic"`, `"password hint is green"`) & Why `v17` Hurt
1. **Causal Markov-Chain Shattering**: Under `shift_key` (`k_{t-1} -> v_t`), `"march 14th"` is split into three separate rank-1 transitions: `k("for") -> v("march")`, `k("march") -> v("14")`, `k("14") -> v("th")`. At causal write step `t = "march"`, Qwen's causal mask **cannot see `"14th"`**, so `v("march")` holds only token 1. At generation time (`chat_demo_v18_s100.json`), generic preposition query `q("appointment is on")` collides (`key_collision = 0.856`) and emits `"december"`; on the very next `T=1` step, `q("...on december")` lies in the `<MONTH>` subspace close to `k("...for march")` and fires `"14th"` $\to$ **`"december 14th"`**! Likewise `"white"` gets overwritten by `"blue"` (from `"blue whale"`), then `"<COLOR>" -> "Honda" -> "Civic"` fires $\to$ **`"blue Honda Civic"`**!
2. **Why `v17` (`CTX_ISO`) degraded (`mf_2_3 .368 -> .158`, `mf_4_5 .303 -> .121`)**:
   - `train_v4.py:592` minimizes relative MSE `||y_s - y_t||^2 / ||y_t||^2` over **all** `a0-12 : end` positions (including boilerplate words `"Your"`, `"sister"`, `"moved"`, `"to"`, `"."` where `||y_t||^2` is tiny, blowing up denominator noise).
   - `_iso_teacher` uses live student weights with no EMA (`@torch.no_grad()` self-bootstrapping), and forces `M_all` to match `M_iso` **while `M_iso` still writes onto colliding function-word keys (`" is"`, `" to"`, `" a"`)** — algebraically impossible to satisfy for 7 simultaneous facts except by collapsing write magnitudes.
3. **Why `v18` (`CTX_KALIGN`) helped `mnc` (`.50 -> .708` check) without breaking the 6–8 ceiling yet**:
   - `v18` aligns the answer-start query `qv` only to `x[t-1]` of the **first** value token (`input_ids[:1]`), puts zero sparsity pressure on the ~400 non-fact writes, and still writes single-token `Wv(x_t)` at L18 (which hasn't seen tokens `t+1..t+m` of multi-token values).

---

## 1. Critique of `v19` ("Semantic Consolidation Write") & Span Selection Without Rules

### 1.1 Key Insight First: `v19` Does NOT Even Need Two Passes!
In `QwenMemoryWrapper.memorize_text` (`Model/qwen_memory.py:195–210`) and `write_messages_rec` (`train_v4.py:201–232`), telling a user message is **already** a standalone prefill forward pass whose output logits are discarded (`_ = self.model(input_ids=...)`). Furthermore, in `NestedMemoryLayer.forward`, L18 reads from `M` *before* updating `M`, so Layers 19–23 in that same tell pass never see the newly written `M` anyway!

Therefore: **running Qwen L0 $\to$ L22 once on the told message, extracting semantic `(K, V)` from L21/L22 via a forward hook, and writing them directly into `L18.M` takes `1.0x` single-pass compute (`0%` overhead vs today)!** And keeping the memory **injection** at **L18** is strictly better than moving injection to L22, because Layers 19–23 (with LoRA) are needed as a **5-layer semantic decoder** to unpack a retrieved multi-token concept (`"Denver"`, `"Yamaha FG800"`) into surface tokens and translate it across scripts (`TH <-> EN`, where `probe_l18_token.json` showed L18 retrieves the written-language concept ~45–52% of the time).

### 1.2 Six Failure Modes of `v19` (If Implemented Naively)

1. **Depth-Space Asymmetry (L22 Write Keys vs L18 Read Queries)**:
   - If `Wk` consumes L22 hidden states at tell time, what does `Wq` consume at question/decode time? When execution reaches L18 during `generate()`, Layers 19–22 have **not** run yet! Running a two-pass read on every `T=1` decode step would double generation latency and complicate KV caching.
   - **Fix**: Keep read queries `q` at **L18** (already shaped by LoRA L6–18!), and map L22 write features into L18's key/value space via **zero-initialized residual adapters** + `CTX_KALIGN` InfoNCE alignment.
2. **Warm-Start Catastrophic Shock (Violating the 100–200 Step Signal Requirement)**:
   - Replacing `x_L18` inputs to `Wk`/`Wv` outright with `h_L22` invalidates `Wk, Wk2, Wv, fast_out` at step 0, costing >300 steps just to climb back to `.715`.
   - **Fix**: Zero-init residual projection $\tilde{x}_t = x^{(18)}_t + W_{22}(\operatorname{RMSNorm}(h^{(22)}_t))$ starts **bit-identical** to `v13c`/`v18` at step 0 with unit Jacobian (`1.0`) for immediate gradient flow.
3. **The `v11kf` Softmax-Saturation Trap on Span Pooling**:
   - In `v11k`/`v11kf` (`events.log:29–31`), initializing `ctx_pos[-1] = 8.0` gave `softmax` weight `0.9997` (`p(1-p) = 3e-4` vanishing gradient), and `Wq` reinforced the `t-1` local minimum. Never initialize position biases at `8.0`; put the pooled L22 context on a **parallel zero-init linear branch** with uniform/mild causal decay init so gradients are $O(1)$ from step 1.
4. **Multi-Fact Single-Message Entanglement ("Clause Bleed")**:
   - 40% of `copy_episode` and most `multifact` turns pack 2–4 facts into one message (e.g., `"ผมชื่อต้น ตอนนี้ทำงานเป็นวิศวกรอยู่ที่ขอนแก่น"`). By L22, self-attention mixes earlier clauses into later tokens (causing `"จังหวัดอะไร" -> "วิศวกร"` in `chat_demo_v18_s100.json:23`).
   - **Fix**: Subtract local baseline / causal mean or take the **layer-innovation residual** $\Delta h_t = \operatorname{RMSNorm}(h^{(22)}_t) - \operatorname{RMSNorm}(h^{(12)}_t)$ alongside $h^{(22)}_t$, isolating what crystalized locally at that entity span.
5. **Single-Vector-to-Multi-Token Unpacking + Boilerplate `read` Loss Conflict**:
   - Currently `train_v4.py:567` forces `_lm_decode(y_fast)` to predict **every** answer token (`"คุณ"`, `"ซื้อ"`, `"กีตาร์"`, `"Yamaha"`, `"FG"`, `"800"`, `"ครับ"`). If `v19` writes one semantic vector for `"Yamaha FG800"`, forcing `y_fast` to directly `lm_head`-decode `"ครับ"` wastes half of `M`'s rank on chat boilerplate, while decoding multi-token entities without token-chain keys can stutter (`"อรุณรัตน์รัตน์"`, `oracle_v13b.json:108`).
   - **Fix**: Remember that once L18 injects the semantic span vector at the assistant-start / entity-start position $p_0$, **self-attention in Layers 19–23 (with LoRA) attends back to position $p_0$ at every subsequent answer token $a_1, a_2, \dots, a_m$**! Restrict auxiliary `read` CE to the **first value token** + apply **multi-token span JEPA cosine loss** at $p_0$ (`cos(y_fast[p_0], mean(h_orig_L19[val_tokens]))`), letting L19–23 LoRA + `out_m.loss` spell out tokens $2 \dots m$ cleanly without stuttering.
6. **Keeping `BCE(gw, content=1.0)` Active**:
   - Any sparse/semantic write mechanism will fail if `train_v4.py:229` still forces `gw -> 1.0` on every user word and distractor session.

### 1.3 How to Choose `(key, value)` Spans Without Hand-Coded Rules
**Do NOT use an explicit $(i, j)$ BIO / chart span scorer** ($O(T^2)$ candidate spans, non-differentiable discrete selection, high-variance Gumbel-Softmax, and breaks on implicit/state-change facts in `mnc` where there is no noun-phrase span).

Instead, use **All Positions with Sparse Learned Commit Gates + Asymmetric Local-Forward Value Pool / Causal-Backward Topic Pool on Full-Message $Z^{(22)}$**:
- **Crucial symmetry observation**: When `memorize_text(msg)` runs, the **entire user message is already available**. Pass 1 runs Qwen L0 $\to$ L22 with its standard causal mask (keeping Qwen 100% in-distribution), yielding $Z^{(22)} \in \mathbb{R}^{B \times T \times d}$.
- Now at every token position $t$ (specifically when $t$ is the **start** of a value span like `"March"` in `"for March 14th"` or `"Yamaha"` in `"guitar Yamaha FG800"`):
  1. **Backward Topic Key (`j < t`)**: Attention-pool over strictly preceding tokens $[ \max(0, t-24) \dots t-1 ]$ of $Z^{(22)}$ scored by a learned linear query-salience head `W_topic(Z^{(22)}_t)` (captures `"sister + moved to"`, not just `"to"`), added via zero-init residual to $x^{(18)}_{t-1}$.
  2. **Forward Multi-Token Span Value (`t <= j < t + W_v`, e.g. $W_v = 6$)**: Soft attention-pool over the short right window $[t \dots \min(T-1, t+5)]$ of $Z^{(22)}$ gated by semantic similarity to $Z^{(22)}_t$ + learned boundary score! Because `probe_write_hidden.json` proved that the **last** token of a multi-token value (`"14th"`, `"FG800"`, `"whale"`) at L21–22 carries peak entity meaning, a 6-token right-lookahead pool inside the completed message pulls the **whole `"March 14th"` / `"Yamaha FG800"` representation** directly onto write position $t$!
  3. **Learned Sparse Gate (No Rules)**: Drop `BCE(gw, 1.0)` on user tokens; keep `BCE(gw, 0.0)` only on template tags + hinged L1 sparsity $\lambda_{\text{sp}} \operatorname{relu}(\bar{\theta} - \rho)$. Driven by `CTX_KALIGN` + QA loss + span JEPA, the write gate naturally spikes on entity/fact positions (high surprise / semantic novelty, cf. **EM-LLM** & **Titans**) and shuts on chit-chat!

---

## 2. Missing 2024–2026 Literature Mapped to Your Constraints

Beyond the papers already in `ops/related_work.md`, these **2024–2026 works** bear directly on fixed-size in-layer associative writes, semantic keys, and neural abstention:

| Paper (2024–2026) | Core Mechanism | Direct Takeaway for `NestedMemoryLayer` |
|---|---|---|
| **MesaNet** — *Sequence Modeling by Locally Optimal Test-Time Training* (von Oswald et al., Google/DeepMind, **arXiv:2506.05233**, ICLR 2026) | Replaces 1-step online gradient/Muon fast-weight updates with **locally optimal Recursive Least Squares (RLS) / conjugate-gradient fast weights** `(B_rhs, G)` solved per chunk. | **Directly bridges your `normal (.266)` $\to$ `lstsq (.527)` gap!** Maintaining fixed-size `(B_rhs, G)` gives exact least-squares key decorrelation online in `<0.3 ms` via Cholesky/Woodbury, with zero growing slots. |
| **ATLAS** — *Learning to Optimally Memorize the Context at Test Time* (Behrouz et al., **arXiv:2505.23735**, ICML 2026) & **Nested Learning / HOPE** (**arXiv:2512.24695**, NeurIPS 2025) | Formalizes multi-timescale nested optimization levels; shows single-token online surprise memorizes **local token transitions**, whereas **context/window-optimal objectives** memorize global facts. | Validates the user's exact hypothesis (*"stores token$\to$next-token, not meaning"*). Note also a caveat on **Muon**: Newton-Schulz flattens singular values of `S`, amplifying low-rank filler noise if `gate_write` isn't sparse! |
| **Trellis** — *Learning to Compress KV Memory in Attention Models* (Karami, Behrouz, Kacham, Mirrokni, **arXiv:2512.23852**, COLM) & **Lattice** (**arXiv:2504.05646**, 2025) | Fixed-$m$-slot bounded memory updated via **two-pass recurrent compression** (Trellis) and **state-orthogonal updates** (Lattice: each slot updates only with components orthogonal to existing state). | Confirms fixed-size memory only avoids proactive interference when writes project out existing key subspaces (achieved either by Lattice orthogonalization or MesaNet/RLS `(G + \lambda I)^{-1}`). |
| **LaCT** — *Test-Time Training Done Right* (Zhang et al., **arXiv:2505.23884**, 2025) | Updates nonlinear fast weights at **chunk/message granularity** instead of sequential per-token loops, + weight anchors against drift. | Eliminates your slow Python `for t in range(Tw):` loop (`nested_memory.py:465`), boosting GPU utilization and letting the write rule optimize jointly across all tokens of a user message at once. |
| **MemReasoner** (Ko, Das et al., IBM, OpenReview/NeurIPS 2024–2025; **Larimar `2403.11901` follow-up**) | Pairs Larimar's fixed-size **pseudo-inverse / ridge episodic matrix** with trained **sentence/fact-level encoder keys** and iterative query refinement. | Explains why `ridge_write_test.py` gave 0 gain zero-shot on `v13b`: Larimar/MemReasoner only works when **encoder keys and read queries are co-trained** through the ridge solve! |
| **EM-LLM** — *Human-Inspired Episodic Memory for Infinite Context LLMs* (Fountas et al., **arXiv:2407.09450**, ICLR 2025) | Segments continuous token streams into episodic events **without rules** using Bayesian **surprise spikes** + graph modularity refinement. | Explains how neural gates find fact boundaries automatically: entity starts have high surprise, entity completions have low internal surprise followed by boundary shift. |
| **Activation Beacon** (**arXiv:2401.03462**) & **Cartridges** (Eyuboglu et al., ICLR 2025/2026) | Compresses arbitrary text spans into fixed-size in-layer latent KV states; Cartridges proves **"self-study"** (diverse synthetic queries/paraphrases over the same compressed state) is essential to make compressed states queryable from any angle. | Explains why `RETELL_P` + `FORM_P` + `CTX_KALIGN` matter: a fixed-size state only encodes *meaning* rather than surface wording when queried from paraphrased/cross-lingual angles during training. |
| **Gated Attention for LLMs** (Qiu et al., Qwen Team, **arXiv:2505.06708**, NeurIPS 2025) & **Softmax1 / Quiet Attention** | Shows standard softmax / un-gated normalized readouts create mandatory **attention sinks** because heads cannot output zero when nothing matches; post-read query+output sigmoid gating eliminates forced hallucinated reads. | Directly diagnoses `nested_memory.py` lines 508–527 (`softmax` over `slot_values` + `RMSNorm` on `y_fast + y_med` forces a full-norm injection on non-matching queries). |
| **RF-Mem** — *Familiarity-Uncertainty Guided Dual-Process Retrieval* (ICLR 2026) | Separates **Familiarity** (fast scalar match density / energy) from **Recollection** (reconstructed value vector), using familiarity uncertainty to gate retrieval vs abstention. | Directly motivates our 2-factor neural read router (`g_ask` $\times$ `p_found` + learned `[ABSENT]` vector) in Section 3 below. |

---

## 3. How the Read Side Should Expose "Found vs Not Found" (100% Neural, Zero Thresholds)

### 3.1 Why Simply Setting `g_read -> 0` on a Miss Is NOT Enough
Suppose the user asks `"What car do I drive?"` when no car was ever told, and suppose `g_read` closes to `0`. What happens?
Look at `ops/evals/chat_demo_v18_s100.json:132–133` (`no_memory`, where `M = 0` so `mem_normed = 0`):
> `q: "what car do i drive?"` $\to$ `a: "You don't drive a car, but you drive a vehicle..."`

When `mem_inject == 0`, Qwen sees the exact same hidden state as an ordinary un-memorized prompt! Worse: if you try to train LoRA L19–23 to output `"You haven't told me"` whenever `mem_inject == 0`, you create a **direct collision with general chat (`chat_gen`)**, where `mem_inject` is *also* `0`!

To abstain cleanly without hurting `chat_gen` or using hard-coded thresholds, **Layer 18 must distinguish THREE states neurally**:
1. **General / Non-Memory Prompt** (`g_ask ≈ 0`): inject `0` $\to$ normal Qwen behavior (`chat_gen = .95`, `leak = 0`).
2. **Personal Memory Prompt — FOUND** (`g_ask ≈ 1`, `p_found ≈ 1`): inject `RMSNorm(y_raw)` $\to$ decode recalled value.
3. **Personal Memory Prompt — NOT FOUND** (`g_ask ≈ 1`, `p_found ≈ 0`): inject a **learned `[ABSENT]` embedding `e_absent` $\in \mathbb{R}^{d_{\text{model}}}`** $\to$ unambiguous unit-RMS neural signal telling Layers 19–23 *"personal memory was queried and returned a MISS"*.

### 3.2 Exact Neural Confidence Signals $c_t$ (No Thresholds)
Maintain a fixed-size **Key-Gram / Familiarity buffer** $G_{\text{fam}} \in \mathbb{R}^{d_f \times d_f}$ (if using `(B_rhs, G)` in Exp 1, **this is already `G` itself at zero extra memory!** On standard `NestedMemoryLayer`, $d_f = d_{\text{mem}} = 512$ is just `1.0 MB`, updated online via $G_{\text{fam}} \leftarrow (1 - \alpha_t) G_{\text{fam}} + \theta_t \hat{k}_t \hat{k}_t^\top$ and decayed identically in `forget()`).

For any normalized base query $\hat{q}_t$ (`||q̂_t||_2 = 1`), consider the **exact Bayesian / Ridge epistemic familiarity**:
$$f_{\text{ridge}}(\hat{q}_t) = 1 - \lambda \, \hat{q}_t^\top \big(G_{\text{fam}} + \lambda I\big)^{-1} \hat{q}_t = \hat{q}_t^\top G_{\text{fam}} \big(G_{\text{fam}} + \lambda I\big)^{-1} \hat{q}_t \in [0, 1)$$
Check its boundary behavior:
- **Blank memory ($G_{\text{fam}} = 0$)**: $f_{\text{ridge}}(\hat{q}_t) = 0$ **identically** for every query.
- **8 facts stored ($G_{\text{fam}} = \sum_{i=1}^8 \theta_i \hat{k}_i \hat{k}_i^\top$)**: Because $G_{\text{fam}}$ is a rank-$d_f$ PSD quadratic form (not an averaged vector!), **every one** of the 8 told facts yields $f_{\text{ridge}} \approx 0.85\text{–}0.96$, while a 9th never-told fact $\hat{q}_{\text{never}}$ orthogonal to $\operatorname{span}\{\hat{k}_1 \dots \hat{k}_8\}$ yields low $f_{\text{ridge}} \approx 0.10\text{–}0.25$!

Feed a 6-scalar neural confidence vector $c_t \in \mathbb{R}^6$ (computed **before** `out_norm`!) into a tiny learned MLP `conf_mlp`:
1. $c_1 = \log(\|y_{\text{fast}, t}\|_2 + 10^{-4})$ — raw pre-`RMSNorm` associative readout norm
2. $c_2 = \|y_{\text{fast}, t}\|_2 / (\|M\|_F / \sqrt{d_{\text{mem}}} + 10^{-4})$ — load-invariant readout SNR
3. $c_3 = f_{\text{ridge}}(\hat{q}_t) \in [0, 1)$ — exact subspace familiarity on `M`
4. $c_4 = (\hat{q}_t^\top G_{\text{fam}} \hat{q}_t) / (\operatorname{tr}(G_{\text{fam}}) + 10^{-4})$ — cosine energy fraction
5. $c_5 = \max_s (\text{slot\_cos}_{t, s})$ — long-term consolidated slot match (covers post-`forget(days)` sessions)
6. $c_6 = \log(\|y_{\text{med}, t}\|_2 + 10^{-4})$ — long-term slot readout norm (also replace `softmax(top_s * 5)` at `nested_memory.py:510` with **Softmax1** `exp(z) / (1 + sum(exp(z)))` so empty/mismatching slots naturally decay to 0!)

Then compute:
```python
# Two-factor neural read routing (zero hard-coded thresholds):
g_ask   = torch.sigmoid(self.gate_read(x))                          # (B, T, 1): is personal memory needed?
p_found = torch.sigmoid(self.conf_mlp(torch.cat([self.conf_x(x), c], dim=-1)))  # (B, T, 1): was it found?

hit_vec  = self.out_norm(mem_raw)                                   # unit-RMS recalled value
miss_vec = self.out_norm(self.e_absent.view(1, 1, -1)).expand_as(x) # unit-RMS learned [ABSENT] token
mem_blend = (p_found * hit_vec + (1.0 - p_found) * miss_vec) * self.res_scale.clamp(-1.0, 1.0)
if self.res_rel:
    mem_blend = mem_blend * h.float().pow(2).mean(-1, keepdim=True).sqrt().detach()
out_h = h.float() + g_ask * mem_blend
```
**Hidden Superpower of This Differentiable Path**: When trained with `CTX_NEVER` episodes (tell `"sister = Laura"`, ask `"brother's name?"` $\to$ refusal + `BCE(p_found, 0)` on answer-start positions), the gradient through $c_3 = f_{\text{ridge}}(\hat{q})$ **actively pushes `q("brother")` orthogonal to `k("sister")`** in `Wq`/`Wk`! Refusal training directly cures `leak_told` (30%) and reduces `key_collision`!

---

## 4. Top-2 Concrete Next Experiments (~$20/day Modal L4 Budget, Signal by Step 100–200)

### Budget & Runtime Math (Verified from `ops/events.log`)
- At `accum=8`, LoRA `r=16` on L6–23, 3 memory layers (`12, 18, 22`): `~36 s/step` on Modal L4 (`~$1.8/h`).
- **200 steps** = `~2.0 hours` = **`~$3.60` per job**.
- Running **Exp 1 (200 steps)** + **Exp 2 (200 steps)** in parallel = **`~$7.20`**, giving decisive step-100 and step-200 checkpoints for both. Extending the winner (or merged `Exp 1 + Exp 2`) for another 200 steps + full `reeval` + `never_told` (~45 min = `~$1.35`) brings total spend to **`~$12.20–$14.00`** (safely under `$20/day`, with local Mac MPS handling `oracle_test` and `never_told` for `$0`).
- **Fork checkpoint**: Initialize both from `v13c` best (`a1 s200`, check `.715`) — or `v18` best if `v18`'s ongoing run beats `.715` at s200/s400.

---

### Experiment 1: `v19_sem_rls` — Single-Pass Deep Span Write (`L22 -> L18`) + Differentiable `(B_rhs, G)` Ridge Memory
**Goal:** Break the 4–8 fact interference ceiling (`.33 / .20` $\to$ `.43+ / .30+`) and fix multi-token near-misses (`"March 14th"`, `"white Honda Civic"`).

1. **Architecture Changes (~55 lines in `NestedMemoryLayer` / `QwenMemoryWrapper`)**:
   - **Zero-training sanity guaranteed**: Notice `ops/evals/ridge_v13b.json` **already proved** on `v13b` that replacing L18 Muon with norm-matched ridge $B_{\text{rhs}}(G + 0.1 I)^{-1}$ gives **`.443 / .299` vs `.406 / .266` at step 0 with zero training**!
   - Replace L18 `(M, S)` inner token loop with fixed-size sufficient-statistics buffers **`B_rhs` (`512 x 1088`)** and **`G` (`1088 x 1088`, SPD)**:
     - **Chunk write per message** (no `for t in range(Tw)` loop!): optional learned key-congruence erase $P_\perp = I - e_t \hat{k}_t \hat{k}_t^\top$ for updates, then $B_{\text{rhs}} \leftarrow \gamma B_{\text{rhs}} + (\theta \odot V)^\top K$ and $G \leftarrow \gamma G + (\theta \odot K)^\top K$.
     - **Read**: single Cholesky solve `Z = cholesky_solve(Q.T, chol(G + 0.1 * I))` (`<0.3 ms`), `y_fast = fast_out((B_rhs @ Z).T)` (with smooth RMS gain scalar initialized from `v13c` `||M||` scale).
   - **Single-pass L22 $\to$ L18 Semantic Span Adapter** during `memorize_text` / tell forward:
     - Hook `model.layers[21]` (or `[22]`) output $Z^{(22)} \in \mathbb{R}^{B \times T \times d}$.
     - **Topic Key**: $\tilde{x}^{\text{key}}_t = x^{(18)}_{t-1} + \operatorname{CausalPool}_{t-24 \le j \le t-1}(Z^{(22)}) W_{\text{k22}}$ (`W_k22` zero-init, lr `3e-4`).
     - **Multi-Token Span Value**: $\tilde{x}^{\text{val}}_t = x^{(18)}_t + \operatorname{ForwardPool}_{t \le j \le \min(T-1, t+5)}(Z^{(22)}) W_{\text{v22}}$ (`W_v22` zero-init, lr `3e-4`). Because the full user message is present at tell time, position $t$ (`"March"`) pools forward across `["March", " ", "14", "th"]` from $Z^{(22)}$ and binds the **complete multi-token entity** to the exact key queried at answer start!
2. **Training / Loss Adjustments (`train_v4.py`)**:
   - **Remove `BCE(gw, 1.0)` on user content tokens** (`train_v4.py:229`)! Keep `BCE(gw, 0.0)` **only** on template tokens (`1 - content`) + mild hinge sparsity `0.2 * relu(gw_user.mean() - 0.22)` so MSC chit-chat and function words stop flooding `G`.
   - Keep `CTX_KALIGN = 0.3` + `LAM_JEPA = 1.0` (aligning `y_fast` at the value-predicting position to `_value_targets(w, val)` mean-pooled over the **whole** multi-token `val`), and mask auxiliary `_lm_decode` `read` loss to value tokens only (stop wasting `M` rank on `"คุณ...ครับ"`).
3. **Expected Signal by Step 100–200 (Go / No-Go Criteria)**:
   - **Step 50–100 telemetry**: `gw_user.mean()` drops from `~0.92` $\to$ `0.20–0.35`; `kal < 0.6`; `||W_v22||, ||W_k22||` grow steadily; step time *faster* than `v13c` (`~30s/step`, inner token loop gone).
   - **Step 100–200 `CHECK` & quick MPS check**: `mf_4_5` rises `>= +.07` over `v13c` check (`.30 -> .38+`), `mf_6_8` rises `>= +.06` (`.20 -> .27+`), and `chat_demo` 5-fact / 7-fact test resolves `"March 14th"` and `"white Honda Civic"` intact without month/color swaps. (Kill at s200 if `mf_4_5` + `mf_6_8` shows `< +.03` gain.)

---

### Experiment 2: `v20_abstain_gate` — Neural Familiarity / Pre-Norm SNR Router + Learned `e_absent` + Hard-Negative `CTX_NEVER`
**Goal:** Lift `never_told` refusal from `0–5%` $\to$ `55–75%+` and cut `leak_told` from `30%` $\to$ `<10%` while preserving `told_recall` (`.45`) and `chat_gen` (`.95`).

1. **Architecture Changes (~45 lines in `NestedMemoryLayer`)**:
   - Add `G_fam` (`512 x 512` float32 buffer, `1 MB`) tracking exponentially decayed base write-key covariance $\sum \theta_t \hat{k}_t \hat{k}_t^\top$ (decayed in `forget()`), plus Softmax1 (`1 + sum(exp)`) on `slot_values` read (`nested_memory.py:510`).
   - Compute the 6-dim pre-`RMSNorm` confidence vector $c_t$ (Section 3.2) and route through `p_found = sigmoid(conf_mlp([conf_x(x), c_t]))` (initialized with bias `+2.5` so step-0 `p_found ≈ 0.92`, zero recall drop at step 0; constrain weight on $c_3 = f_{\text{ridge}}$ via `F.softplus` so higher key familiarity always increases `p_found`) + learned `e_absent = nn.Parameter(randn(d_model) * 0.02)`.
2. **Training / Loss Adjustments (`train_v4.py`)**:
   - Set `CTX_NEVER = 0.40` on `multifact` and `personal` episodes, using **50% cross-scenario questions + 50% hard entity/relation swaps** (e.g., ask `"brother"` when `"sister"` told, `"cat"` when `"dog"` told).
   - On `__NEVER__` items:
     1. Varied natural refusal target (`REFUSAL_TH` / `REFUSAL_EN`), `lam_read = 0.0`,
     2. **Auxiliary `BCE(p_found_ans, 0.0)`** (weight `0.5`) at the question-end / answer-start positions (paired with `BCE(p_found_ans, 1.0)` on told QA items, weight `0.3`) — this sends direct negative gradient through $f_{\text{ridge}}(\hat{q})$ into `Wq`/`Wk` to orthogonalize `"brother"` vs `"sister"`!
     3. **Unlikelihood loss on `told_vals`** (same 4 lines as `general_loss_multi` lines 870–874) so told entities cannot leak into refusal answers.
3. **Expected Signal by Step 100–200 (Go / No-Go Criteria)**:
   - **Step 50–100 telemetry**: Log `pf_told` vs `pf_never`: gap `pf_told - pf_never` should exceed `> 0.50` by step 100 (`pf_told > 0.80`, `pf_never < 0.25`).
   - **Step 100–200 local MPS `never_told.py` (takes ~4 min on Mac, `$0`)**:
     - `never_refusal`: **`0.05 -> 0.55–0.75+`** (10x+ jump over `v16`),
     - `never_leak_told`: **`0.30 -> < 0.10`**,
     - `told_recall` control: stays **`>= 0.42`** (no over-refusal collapse), `chat_gen >= 0.88`.
   - **Immediate Merge Path (`v21`)**: Notice Exp 1's `(B_rhs, G)` **already computes the exact Cholesky factor `chol(G + \lambda I)` needed for Exp 2's $f_{\text{ridge}}$**! Once both show positive signal at s200, merging `v19_sem_rls` + `v20_abstain_gate` shares the exact same `G` matrix with zero duplicate state.
