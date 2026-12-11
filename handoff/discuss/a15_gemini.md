# a15 — `v24` Code Review (`SLOT_ATTN` / `SLOT_NEG` / `JEPA_CTR`), Stacking Risk, & Settings

---

## 1. Real Bugs Found in `SLOT_ATTN` / `SLOT_NEG` / `JEPA_CTR`

1. **CRITICAL — `m.last_slot_qn` is overwritten by `gen_in` BEFORE `SLOT_NEG` reads it (`train_v4.py:528–529, 602, 690–693`)**:
   - `out_m` (`:523`) sets `m.last_slot_qn` (`Model/nested_memory.py:794`) for the never-told question `ids` (`T_qa`), **but `:528` does not save it**.
   - At `:602`, `out_g = w.model(input_ids=gen_in)` runs with grad enabled and `T_gen > 1`, **overwriting `m.last_slot_qn` on all 3 layers with `gen_q` (`"เมืองหลวงของประเทศไทย..."`)**!
   - Then at `:692`, whenever `T_gen != T_qa` (~95% of steps), `qn_.shape[1] != ids.shape[1]` hits `continue` (**`SLOT_NEG` is silently `0.0`!**); when `T_gen == T_qa` (~5%), it penalizes `gen_q` instead of the never-told question!
   - **Fix**: Capture `slot_qns = [getattr(m, "last_slot_qn", None) for m in mems]` at `train_v4.py:529` right after `out_m`, and iterate `for m, qn_ in zip(mems, slot_qns):` at `:689`.
   - *(Verified OK: `st_ = m._grad_state` at `:691` — `st_[2]` **is** the episode's consolidated `V`; `run_multi:1019` consolidates into `_grad_state[2]`, `:1054` restores a clone per QA item, and neither `out_m` nor `out_g` alters `V` in `_commit_state` at `nested_memory.py:455, 832`.)*

2. **`max(0, p0s - 8):p0s + 1` contains ZERO question words (`train_v4.py:699`, and `NEG_KAL` at `:683`)**:
   - In Qwen3.5 `encode_qa` (`train.py:31–43`, cf. `ops/evals/yfast_split.py:20` `q[0, 3:-9]`), `p0s - 8 .. p0s` are **all 9 closing template tokens** (`<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`); the question's own tokens (`"wife's name?"`) end at **`p0s - 9`**.
   - Meanwhile `cummax` (`Model/nested_memory.py:846`) latches peak `c5` (and `c3/c4`) across **all** prompt positions `0 .. p0s`!
   - **Fix**: Slice **`qn_[0, max(3, p0s - 16):p0s + 1]`** (at `:699` and `:683`) so both `p0s` (`y_med` read) and the actual question nouns (`cummax` peak) are pushed down.

3. **`SLOTK_ORTHO` regularizes raw `m.slot_keys` instead of `m._slot_kn()` (`train_v4.py:703`)**:
   - With `SLOT_ATTN > 0`, consolidation (`nested_memory.py:623`), `c5` (`:791`), `SLOT_NEG` (`train_v4.py:698`), and read (`nested_memory.py:791`) all use `m._slot_kn() = F.normalize(slot_keys + sk_B(sk_A(slot_keys)))`. Leaving `:703` on raw `m.slot_keys` leaves the rank-64 `sk_B @ sk_A` adapter free to re-collapse keys. **Fix**: `Kn = m._slot_kn()` at `:703`.

4. **`JEPA_CTR` redundant forward + 1-fact cold-start zero (`train_v4.py:709, 721–725`)**:
   - `:709` runs uncached `_value_targets(w, val, dev)` on **every** QA item and discards `tgts` when `JEPA_CTR=1` — move `:709` into `else:` (`:732`).
   - Layer order `li = 0, 1, 2` (`[L18, L12, L22]`) **does** match between `ys` (`Model/qwen_memory.py:149`) and `_value_targets` (`train_v4.py:495`), **but** if the first QA item has 0 negatives (`Tl.shape[0] == 1`), `mu = Tl.mean(0) == Tl[0]` makes `Tl - _TGT_MEAN[li] == 0` at `:725`. Only update `_TGT_MEAN[li]` when `Tl.shape[0] >= 2`.

---

## 2. Stacking Risk: Drop `JEPA_CTR` From `v24` (Run `JEPA_CTR` in `v24b`)

- **`JEPA_CTR` is by far the single riskiest item**:
  1. At `JEPA_TAU = 0.15` (`train_v4.py:349, 728`), step-0 InfoNCE jumps `0.2 → ~2.08` with **`1/0.15 = 6.7×` larger gradient**, rotating `y_fast` (`||y_fast|| ≈ 33`) **90° away** from `v21a`'s carrier $\bar{y}_{\text{fast}}$ in 250 steps.
  2. LoRA L19–23 and `conf_mlp` (`c1, c2`, `nested_memory.py:671, 683`) are calibrated around `hit = out_norm(y_fast + y_med)` riding on that `y_fast` carrier (`r8` `SLOT_OFF`); rotating `y_fast` mid-run risks breaking LoRA's readout and confounds whether gains/regressions came from `SLOT_ATTN` or `JEPA_CTR`.
- **Keep everything else (`v22 + v23a + SLOT_ATTN=64 + SLOT_NEG`)**: they all start **step-0 identical** to `v21a` sharp, act coherently on the slot path, and give a **clean A/B against Kaggle `v23a`** (`v22 + v23a` vs `+ SLOT_ATTN + SLOT_NEG`). Test `+ JEPA_CTR` (with gentler `LAM_JEPA=0.15, JEPA_TAU=0.25`) next once `SLOT_ATTN` is validated.

---

## 3. Settings Check

- **`SLOT_ATTN=64` & LR (`Model/nested_memory.py:143–150`, `train_v4.py:1280`)**: **Keep `SLOT_ATTN=64` and `CONF_LR * 0.1` (`2e-3`, `wd=0`)**. Because `sq`/`sk` have `bias=False` before `F.normalize`, the `32×` norm gap (`||x||=32` vs `||slot_keys||=1`) cancels out exactly, and `2e-3` over 250 steps gives `~0.3–0.7` relative adapter norm.
- **`SLOT_TAU`**: **Keep `SLOT_TAU=0.25` (`SLOT_TOPK=2, SLOT_TEMP=15.0`)**. Your `v21a` `tau=.15` eval (`.496` told vs `.521` at `.25`) confirmed lowering `tau` re-blurs rank-2 slots; training `SLOT_ATTN` with `tau=.25` + `YMED_READ=0.5` lifts told cosines above `.25` cleanly.
- **`SLOT_NEG` margin & weight (`train_v4.py:700`)**: **Tighten margin `0.25 → 0.15` and set `SLOT_NEG=2.0`**.
  - At cosine `0.25 == SLOT_TAU`, `Softmax1` weight is still **`w_s = 1/(1+1) = 0.50`** (half the wrong slot leaks into `y_med`!), and `(0.35 - 0.25)^2 = 0.01` divided by `len(items) ≈ 7` (`:1089`) contributes `< 0.003` loss.
  - Margin **`0.15`** + **`SLOT_NEG=2.0`** drives `z = (0.15 - 0.25)*15 = -1.5` (`w_s = 0.18` at margin, `c5 < 0.25`) and gives `8×` stronger gradient against `brother→Laura` / `wife→Mr. Tanaka` leaks.
