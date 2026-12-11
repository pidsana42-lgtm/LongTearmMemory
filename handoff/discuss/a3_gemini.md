# a3 — Code-Verified Diagnosis & Next Priority (Gemini Carbon)

## 1. Why `told_recall` Dropped (`.45 → .367`) & Why `refusal` Stayed `.20` Despite `p_found` `.90 vs .22`

### A. Half the `.45 → .367` Recall Drop Is the `v18 s100` Fork, Not Abstain
1. **Confounded baseline (`r3_results_for_carbon.md:6–9, 25–26`, `ops/v20c2/modal_v20c2_job.py:40`)**: Both `v20c2` and `v20m2` forked **`v18 s100`** (which *already* dropped `direct` `.391 → .350` and `mf_4_5` `.327 → .281` vs `v13c`) + turned on `WGATE_SPARSE` (`train_v4.py:227–232`) for only 100 steps.
2. **Smoking gun**: `v20m2` has **neither** `Softmax1` nor `e_absent` (`Model/nested_memory.py:688, 721–731`), yet landed on the **exact same `.367` `told_recall`** as `v20c2`.
3. **Note on `Softmax1` (`Model/nested_memory.py:688–692`)**: With `topk=16` (`z = top_s * 5.0`), even at cosine `0.2`, `16 * exp(1) / (1 + 16 * exp(1)) = 0.977` — `Softmax1` barely attenuates noise unless `z` is centered (`5.0 * (top_s - 0.35)`).

### B. Three Code Bugs Explaining `p_found = .22` (Train) → `.20` Refusal / `.62` Invented (Gen)
1. **Layer 22 Overwrites L18's `[ABSENT]` Signal (`Model/qwen_memory.py:71, 123–148`, `Model/nested_memory.py:735–743`, `train_v4.py:592`)**:
   - Popping `MEM_ABSTAIN` onto L18 only left **peer Layer 22 (after L18!)** with `abstain=""`.
   - Worse, for `carbon`, `train_v4.py:592` still applies `(0.85 - gr.max()).clamp(min=0)` on `never=True` across **all `mems` (`[L18, L12, L22]`)**. So 4 layers *after* L18 injects `e_absent`, **L22 opens `g_read >= 0.85` and injects full unit-RMS `out_norm(M_22 @ q_22)` crosstalk right before `lm_head`**, fueling `"brother's name is math"`.
2. **Severe Gradient Dilution (`~4%`) + `NEARMISS_P=0.7` Entity Bias (`train_v4.py:966–1016`)**:
   - `CTX_NEVER=0.4` fires on `58.8%` of episodes (`23.5%` overall), adding **1** `__NEVER__` item against **3–8** told `qa` items, then divides `qa_sum / len(items)` (`train_v4.py:1016`). Only **~4%** of QA gradient weight is `__NEVER__` (and 70% of that is near-miss `"not X, but Y"`, which still trains LoRA to emit a told entity!). In 100 steps, pure refusal got ~10 effective steps vs ~960 entity-answering steps.
   - Also, `train_v4.py:592` checks `gr.max()` over the whole sequence rather than `gr[:, p0]`: `g_read(x_p0)` (`nested_memory.py:719`) can stay small (`~0.2–0.4`) at `p0`, scaling down `e_absent` right at the decision token, while unlikelihood (`train_v4.py:639`) only penalizes `p0` (token `"คุณ"`/`"You"`), missing mid-sentence `leak` (`.183`).
   - *(Also check `chat_demo.py`: `QwenMemoryWrapper.generate` defaults to `update_memory=True` at `Model/qwen_memory.py:220, 253`, which writes the question itself into `M` & `G_fam` at `nested_memory.py:669` before `T=1` decode if `update_memory=False` isn't passed!)*

### C. Single 4-Minute Local Diagnostic (`never_told.py`, Zero Training)
Run `never_told.py` (n=60) on `v20c2` logging `(p_found[p0], ans_has_refuse_str)` under **3 forward-hook toggles**:
1. **Normal `v20c2`**.
2. **Clamp `L18.p_found = 1.0`** (tests L18 false-negative cost: if `told_recall` jumps `.367 → .43+`, `e_absent` is contaminating told reads; if it stays `~.37–.39`, the `.45 → .37` drop is the `v18 s100` fork — also confirmed if missed told answers are *wrong entities* rather than false refusals).
3. **Zero `L22` output when `L18.p_found < 0.5`** (tests if L22's un-abstained unit-RMS readout is suppressing refusal on `never_told`).

---

## 2. Explicit Refusal-Prefix Logit Bias vs In-Layer Neural Signal

**Do NOT wire `(1 - p_found)` to hard-coded vocab token IDs.**
1. **Breaks rules & tokenization**: Hard-coding token IDs (`"ไม่"`, `"You"`, `"I"`) violates *no hand-coded gate overrides*, breaks language generality, and **fails on Thai/EN prefixes anyway** because `"คุณยังไม่ได้บอก..."` and `"คุณชื่อต้น..."` (and `"You haven't..."` vs `"You drive..."`) share token 0!
2. **Clean 100%-Neural Equivalent (Same Direct Logit Power, Zero Token Rules)**:
   - **Share L18's `p_found` to L22 + put a learned `e_absent_L22` at Layer 22**: Gate L22's memory injection by L18's `p_found` (`hit_L22 * p_found_L18 + miss_L22 * (1 - p_found_L18)`). Because L22 sits 1 block before `norm + lm_head`, `e_absent_L22` acts directly as a **learned, language-agnostic full-vocab refusal logit bias** without touching `lm_head` or token IDs.
   - **Symmetric `_lm_decode` read loss on `miss` (`train_v4.py:576, 991`)**: Told items get direct logit-space gradient via `_lm_decode(w, y_fast)` (`lam_read=1.0`), whereas `__NEVER__` sets `lam_read=0.0` (`train_v4.py:991`). Adding `0.5 * CE(_lm_decode(w, miss_blend[:, p0:p0+3]), tgt[:, p0:p0+3])` trains `e_absent` directly in `lm_head` space!
   - **Pin `g_read` at `p0` & latch `p_found` in `T=1` decode**: Replace `gr.max()` at `train_v4.py:592` with `gr[:, p0:p0+3].mean()` so `g_read` actually opens at `p0`, and cache prefill's `p_found[:, -1:]` during `T=1` decode (when `not do_write` and `NEARMISS_P==0`) so `x_t` drift ("Your brother's name is...") cannot flip `p_found` back toward `1.0`.

---

## 3. Concrete Next Priority (1 Modal Backup + Kaggle 30h/wk T4x2)

1. **Wait for 06:00 Kaggle `v19c`/`v19m` + current `v20c2 s300`** (already paid), and run the **free 4-min MPS 3-toggle diagnostic** above.
2. **Fork from `v13c s200` or the `v19` winner — DROP `v18 s100` (`CTX_KALIGN` was null and cost `-4%` direct recall).**
3. **Use Kaggle T4x2 (2 GPUs in 1 session = free, saves Modal backup for final SOTA run)** to run a clean 250-step A/B **before** ramping `v21` near-miss:
   - **Code integration fix required first (`Model/nested_memory.py:236, 367–427`)**: Currently `SEM_RLS` has `assert abstain != "carbon"` (`:236`) and `flush_sem` (`:367–427`) never updates `G_fam`! Unify them: in `SEM_RLS`, reuse `G_rls` (`d_key x d_key`, already inverted at `:403`) directly for `c3 = 1 - rls_lam * <q, Z>` (zero extra `G_fam` buffer or second `solve`!).
   - **GPU 0 (`v20c3_pure` on `v19` winner / `v13c`)**: Pure abstain first (`NEARMISS_P=0`, `CTX_NEVER=0.5` across `multifact` + `personal`, upweight `__NEVER__` loss `3.0x` before `/ len(items)` at `train_v4.py:1016` so refusal gets ~20% gradient share, L18 `p_found` gating L22 + `e_absent_L22` + `_lm_decode` miss loss). Target @s200: `refusal >= .55`, `told_recall >= .43`.
   - **GPU 1 (`v21_nearmiss`)**: Same fixes + `NEARMISS_P=0.5` + familiarity-gated rank-64 `near_vec` (instead of constant `0.3 * hit` at `nested_memory.py:715`). Running GPU 0 (`NEARMISS_P=0`) alongside GPU 1 (`NEARMISS_P=0.5`) on T4x2 isolates for `$0` whether `"not X, but Y"` helps or dilutes refusal.
