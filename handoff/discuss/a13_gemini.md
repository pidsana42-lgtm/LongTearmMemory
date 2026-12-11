# a13 — Problem 6 Split Verdict, `v23` Sanity Check, & Open Questions (`3a–3d`)

---

## 1. Problem 6 Split (`ops/evals/yfast_split_v21a.json`): Agreed — `(d)` Is Primary, Drop `(a)` & `x_null`

1. **Verdict**: **100% agree on `(a)` and `(d)`.**
   - **`(a)` is cleanly refuted (`cos = −.16`)**: `(G + λI)^{-1}` (`Model/nested_memory.py:296–298`) already ridge-whitens the dominant written key direction, so `y_fast` is not uniform token-value bleed $\bar{v}_w$. **Drop value centering `(a)`.**
   - **`(b)` position-`p0` template collapse is tiny (`+.04`: `.69` vs `.65`)**: **drop `x_null`.**
   - **`(d)` (`LAM_JEPA = 0.5` positives-only cosine, `train_v4.py:480–492, 687–696`) + `(b/c)` `.69`/`.44` `_feat` cone (`Model/nested_memory.py:260–262`)**: Qwen's isolated `" " + val` hidden states already sit in a `.78–.81` cone, and `q` has `.69` cosine even between English and Thai (`ops/evals/yfast_split.py:31`) because `Wq(in_norm(h))` + PSD `vec(p p^T)` (`tr=1`) share 69% of `||q||^2`. Positives-only cosine JEPA exploits that shared `.69` query component to output the constant JEPA target centroid $\bar{t}$ on all 3 layers (`.89–.95`).
2. **Cheapest 2-line smoking-gun check (`ops/evals/yfast_split.py:39–43`, 5s MPS, 0 training)**:
   - Log **`cos(YF, tg.mean(0, keepdim=True))`** (expect **`> +.75`**, even on `"เมืองหลวงของฝรั่งเศส"`!) and **`cos(YF[:4] - YF[:4].mean(0), tg[:4] - tg[:4].mean(0))`** (tests whether subtracting the constant centroid already reveals per-fact alignment underneath the `.91` floor).
3. **Resulting `v24` recipe (minimal)**:
   - **`(d)` Centered + Episode-Contrastive JEPA (`train_v4.py:491, 687–696`)**: subtract a precomputed 100-value Qwen layer mean $\bar{t}_\ell$ inside `_value_targets` before `F.normalize` (works even on 1-fact episodes!) + InfoNCE (`tau=0.15`) against the episode's other `vals` (`train_v4.py:989`).
   - **`(c)` Zero-init input centering + trace-free poly in `_feat` (`Model/nested_memory.py:256–262`)**: `xc = x - self.x_mu` (`x_mu` zeros `1024`, step-0 exact!) + `outer - (I / poly_dim)` — centers both `k` (`.44`) and `q` (`.69`) in 4 lines with zero episode buffers.

---

## 2. `v23` Code Sanity Check (`Model/nested_memory.py` & `train_v4.py`)

- **`ROUTER_BAL_LR=5e-3` & `valid > 0` (`Model/nested_memory.py:516–523, 599, 761–763`)**: Verified clean — `router_bias` only touches detached `.argmax`/`.topk` indices (zero autograd version-counter risk), and at `accum=4` (`~6` consolidations/step $\approx 1,500$ updates in 250 steps) `5e-3` easily crosses the `2–4` p90 logit gap.
- **`EP_RANK` exclusion (`:436, 593`)**: Good catch — coupling rank and consolidation salience `bs` would shrink `c` at `:593`; defer decoupled rank to `v24`.
- **Two quick catches before `00:00` launch**:
  1. **Eval env split (`r13:20`)**: Do **NOT** set `SLOT_CONF=1` when evaluating **`v23a` (GPU0)**! `v23a`'s `conf_mlp` is trained on unmasked `c5` (`~.45`) without `conf_w5`; setting `SLOT_CONF=1` at eval on `v23a` zeros `c5` on unrouted/empty slots and shifts `conf_mlp`'s operating point (`nested_memory.py:774–783`). Use `SLOT_CONF=1` **only** when evaluating **`v23s` (GPU1)**; keep `ROUTER_BAL=1` + sharp read (`SLOT_TOPK=2 SLOT_TAU=0.25 SLOT_TEMP=15`) on **both**.
  2. **`conf_w5` init (`nested_memory.py:211`)**: At `-4.0`, AdamW (`CONF_LR=2e-2`, 100-step warmup + cosine over 250 steps $\implies \sum \text{lr}_s \approx 2.75$) can only move `conf_w5` up to `~ -1.25` (`softplus = 0.25`, `< 0.08` logit swing), leaving `conf_mlp[:, 19]` to do almost all the work. If still editable, `torch.tensor(-1.5)` (`softplus = 0.20`, step-0 `p_found` shift `< 0.005`, reaches `softplus(+1.25) = 1.50`) lets the monotone prior actually engage; if already frozen, `conf_mlp[:, 19]` is in `CONF_LR` (`train_v4.py:1236`) so `v23s` still works.

---

## 3. Open Questions (`3a–3d`)

- **`3a` (`v23` post-run judgement)**: **Yes — use `never_told` `n=120` + full `capacity_check` (`n_per_bucket=40`, `multifact.py:85`) + `eval_chat_return` (`n=30`) + `chat_demo`, all under sharp read.** Because `never_told_eval.py:35, 42–49` draws deterministic pairs from `seed=4242` before calling `generate`, remove the `len(samples) < 12` cap (`:59`) so we can also do **paired McNemar** on identical `(a_sc, bf)` items (`SE` drops from `±.065` at `n=60` to **`±.028` paired** at `n=120`!).
- **`3b` (`NT_CHECK=20` noise in `score`, `train_v4.py:1135, 1372–1382`)**: At `n=20`, `0.15 * (refusal - leak)` has `1 SD ≈ ±0.027` (`~70%` of total `score` variance!). Since `train_v4.py:1379–1382` **already saves both `_blank.pt` (best) and `_last.pt`**, keep `0.15` (or `0.10` / `NT_CHECK=40` if cheap) and **always run the `n=120` final eval on BOTH `_blank.pt` and `_last.pt`**.
- **`3c` (Two-clause `"never told X, but told Y"` if `v22a` wins)**:
  - **Why `CARBON_NEAR` hurts refusal**: injecting `near` into `miss` **at `p0`** (`nested_memory.py:838–840`) feeds entity `Y` before Clause 1 starts, tempting LoRA L19–23 to blurt `Y` directly without refusing.
  - **Clean `v24/v25` solution (zero refusal-precision loss)**: Keep `miss = out_norm(e_absent)` **100% pure at `p0..p0+4`** so Clause 1 ALWAYS refuses first (note `never_told_eval.py:24–27` checks `REFUSE` *before* `leak_told`, so `"You didn't tell me X, only your dog Mango"` already scores as `"refusal"`!). Gate `near2` by a learned **clause-boundary gate `g_near(x)`** supervised `BCE -> 0` on `p0..p0+3` and `BCE -> 1` only after the refusal clause when topic familiarity `c3 > 0.3` (plus `train_v4.py:641–643` already flips `p_found -> 1` at `yp = _vpos(near_val)`!).
- **`3d` (`ops/evals/personamem_eval.py` fixes for a fair external test)**:
  Beyond **`w.end_session()` per snippet** (`:81–85`, preventing 3 snippets from overflowing `n_buffer=64`) and **keeping assistant context**, fix 4 concrete biases in `personamem_eval.py` + `eval_nested.py`:
  1. **Chunk truncation bug (`personamem_eval.py:40` + `eval_nested.py:51–52`)**: `chunks(max_tok=150)` + 14 chat-template tokens = `164 > max_length=160` in `_feed`, clipping `<|im_end|>` off every full chunk! Lower `max_tok=135`.
  2. **Don't feed verbose assistant prose as `role="user"` (`eval_nested.py:47`)**: In `benchmark.csv:92`, assistant turns repeat 300-word emails verbatim twice; wrapping them as `role="user"` floods `M`/`ep_x`. Only prepend `assistant[-250:]` (in proper `[assistant, user]` template) when the following `user` turn is short (`< 30` words / anaphoric).
  3. **Use `acc_lift` (PMI `argmax_k (s_mem[k] - s_nom[k])`, `:92`) + first-24-token `lift_24` as headline**: In `benchmark.csv:92`, `wrong[2]` starts `"You might enjoy..."` while `correct_answer` starts `"Since you already practice yoga..."` followed by 75 boilerplate tokens (`:48, 59`) — Qwen-0.8B's prior strongly favors generic `wrong[2]` without context, and tokens `25..96` dilute the persona prefix 4×!
  4. **Add an in-context Qwen-0.8B ceiling (`acc_ctx`)** on the exact same 3 snippets in prompt (`benchmark.csv:92` requires inferring `"yoga/meditation"` from `"20 quiet minutes on the mat"`), so we report `% of 0.8B in-context lift recovered`.
