# a9 — Lightning L4 Launch Plan, `v23` Code Audit (`file:line`), and Hyperparameter Weights

---

## 1. Sequencing: What Runs on Lightning L4 Now vs Kaggle T4x2 at `00:00`

1. **On Lightning L4 NOW (as soon as `apiLockdown` clears): Launch `v23b` (`+SLOT_LS=1`) forked from `v21a s250 blank`.**
   - **Why `v23b` first**: L4's native `bf16` + live stdout gives immediate step-25/50/100 visibility on the highest-upside change (`ls_active`, `router_bias` spread, `nt_refusal`/`nt_leak`), testing whether exact Dual-Woodbury slot consolidation kills the `.74–.91` slot-value blur right away.
2. **On Kaggle T4x2 (~11h quota left = one ~5.5h 2-GPU session) after `v22` finishes (~00:00):**
   - **Fork BOTH Kaggle GPUs from the `v22` winner (`GPU0 = v22_win + v23a [SLOT_LS=0]`, `GPU1 = v22_win + v23b [SLOT_LS=1]`)** — *provided `v22` improves over `v21a`* (otherwise fork both from `v21a`).
   - **Why**: Putting `v23a` vs `v23b` side-by-side on the two T4s from the **same** `v22` winner gives you a **100% unconfounded A/B of `SLOT_LS=1` vs `SLOT_LS=0`** *and* stacks `v23`'s slot fixes directly onto `v22`'s `L18` (`NEG_KAL` + `CONF_NINV` + `L22_SILENCE` + `SEM_BX=x`) fixes in a single 5.5h session! *(If Lightning stays locked down tonight, that single T4x2 session still delivers both `v23a` and `v23b` cleanly.)*

---

## 2. Exact L4 24GB Config, Speed, and 4 Bugs Found in Current `v23` Code

### A. L4 24GB (`bf16`) Runtime & Env
- **Precision & Memory**: Keep default `dtype=torch.bfloat16` (`train_v4.py:1156` — native L4 Ada Tensor Cores, no `GradScaler` needed) + **`MEM_CKPT=16`** (`Model/nested_memory.py:425, 648`). Modal L4 only OOM'd in `v13–v20` because `MEM_CKPT` was `0` on L12/L22's Muon loops; with `MEM_CKPT=16` + L18's loop-free `SEM_RLS`, peak VRAM is **~11 GB (`0%` OOM skips)**.
- **Speed & Schedule**: `ACCUM=8`, `STEPS=250`, `EVAL_EVERY=100` (`NT_CHECK=20`) $\implies$ **`~30–34 s/step` (`~2.3–2.5h` total wall-clock)**.
- **Exact Env (`v23b` on L4)**:
  ```bash
  STEPS=250 ACCUM=8 EVAL_EVERY=100 LR=1.5e-4 LORA_RANK=16 LORA_LR=1e-4 LORA_START=6 MEM_CKPT=16 \
  SEM_WRITE=pool SEM_RLS=1 SEM_BX=x MEM_ABSTAIN=carbon L22_SILENCE=1 \
  CONF_LR=2e-2 CONF_BIAS=0.5 CONF_FEAT=bounded CONF_NINV=1 \
  CTX_KALIGN=0.3 NEG_KAL=1.0 CTX_NEVER=0.4 HARD_NEG=0.5 NEARMISS_Q_P=0.7 NEARMISS_P=0 \
  PF_LOSS=1 UL_FULL=1 NEVER_W=3 NEVER_HINGE_OFF=1 NT_CHECK=20 WGATE_SPARSE=1 \
  ROUTER_BAL=1 SLOT_LS=1 SLOT_TOPK=2 SLOT_TAU=0.25 SLOT_TEMP=15.0 \
  YMED_READ=0.5 SLOTK_ORTHO=2.0 SLOT_LS_LAM=0.20
  ```
  *(Note: if `v21a` was trained without `NEG_KAL`/`CONF_NINV`, turning them on here matches `v22a`; if you want a pure slot-only delta against `v21a` on Lightning, omit `NEG_KAL/CONF_NINV/NEARMISS_Q_P/UL_FULL/WGATE_SPARSE` on Lightning and stack them after `v22`.)*

### B. Four Bugs / Risks in Current `v23` Implementation (`file:line`)

1. **CRITICAL — Peer Layers `L12` & `L22` Write With Sharp `Softmax1` in `_consolidate_ls` (`:549–552`) But Read With Un-Centered `F.softmax(* 5.0)` in `forward()` (`Model/nested_memory.py:776–782`)!**
   - In `Model/qwen_memory.py:71, 123`, `MEM_ABSTAIN="carbon"` is popped onto **L18 only**, so `L12` and `L22` have `self.abstain == ""`.
   - When `SLOT_LS=1`, `consolidate()` (`nested_memory.py:507–508`) runs `_consolidate_ls()` on **all 3 layers**, solving `A(V0 + dV) ≈ Y` for `Softmax1((cos - 0.25) * 15)` (`:549–552`, which scales up `dV` whenever `sum(ws) < 1`).
   - Then in `forward()` (`:776–782`), because `L12` and `L22` have `self.abstain == ""`, they fall into the `else:` branch `w_s = F.softmax(top_s.values * 5.0, dim=-1)` (`:782`) — ignoring `SLOT_TAU`, `SLOT_TEMP`, and `Softmax1`, and multiplying amplified `dV` by weights summing to `1.0`!
   - **1-line fix (`Model/nested_memory.py:776`)**:
     ```python
     if self.abstain == "carbon" or "SLOT_TAU" in os.environ or "SLOT_TEMP" in os.environ:
     ```
2. **CRASH ON FP16 T4 — Mixed-Dtype / Half `linalg.solve` in `_consolidate_ls` (`Model/nested_memory.py:531, 559–561`)**:
   - Fine on L4 `bf16` (no `autocast`, memory params are `fp32`), **but on Kaggle T4 if `amp.autocast(fp16)` wraps the forward**, `self.slot_val_proj(x)` (`:531`) produces `fp16` `target_y` $\implies$ `res` is `fp16` while `G` (`:560`, `torch.eye` default `fp32`) is `fp32`, crashing `torch.linalg.solve(G, res)` (`RuntimeError: expected Float, found Half`)!
   - **Fix (`Model/nested_memory.py:528, 560–561`)**: Wrap `_consolidate_ls` body in `with torch.amp.autocast("cuda", enabled=False):` and pass `G.float(), res.float()`.
3. **SCALE & METRIC TRAP — `SLOTK_ORTHO` Folded Into `kal_l` (`train_v4.py:680–684`)**:
   - Dividing by `max(CTX_KALIGN, 1e-6)` then multiplying by `CTX_KALIGN` (`:683–684`) silently zeroes out `SLOTK_ORTHO` if `CTX_KALIGN == 0` and pollutes logged `row["kal"]`. Add `ortho_l` directly to `total` at `:684`.
   - Also check `:432` (`Model/nested_memory.py`): `ep_s` still ranks the 64-slot buffer by raw `gw_pair` instead of `(theta / max(self.max_lr, 1e-8)).reshape(-1)`, letting low-`gate_lr` filler tokens crowd out facts before `_consolidate_ls` runs.
4. **MULTI-SESSION AUTOGRAD SAFETY — In-Place `self.router_bias.add_()` (`Model/nested_memory.py:518, 538, 756`)**:
   - Currently safe only because `top_exp.values` isn't used downstream of `.topk()`. Write `(r_logits.detach() + rb).topk(...)` at `:538` and `(r_logits.detach() + self.router_bias).topk(...)` at `:756` so `router_bias` never enters the autograd graph while mutated across multi-session episodes.

---

## 3. Recommended Weights: `YMED_READ`, `SLOTK_ORTHO`, `SLOT_LS_LAM`

- **`YMED_READ = 0.5`** (`train_v4.py:589–592`): Half the weight of `y_fast`'s `read` CE (`1.0`). Gives `slot_val_proj`, `slot_keys`, and `router` (`w_exp`) direct `lm_head` gradients on every step without dominating `out_m.loss`. *(Expect logged `read` to start `~4.0–5.0` instead of `~2.2` because `:592` adds into `read`.)*
- **`SLOTK_ORTHO = 2.0`** *(with current `.pow(2).mean()` at `train_v4.py:683`)*: Because `Kn @ Kn.T - I` is `(8, 256, 256)`, `.mean()` divides by `65,536`, making the raw penalty on `v21a` (`p99 = .195, max = .838`) only **`~0.0015`**. At `SLOTK_ORTHO = 2.0`, initial loss is `~0.003` (strong enough to pull `.84` collisions below `.20` in ~150 steps; whereas `0.05` would only be `7.5e-5`).
- **`SLOT_LS_LAM = 0.20`** (`Model/nested_memory.py:560`): Bounds worst-case singular-value amplification $\max_\sigma \frac{\sigma}{\sigma^2 + \lambda} = \frac{1}{2\sqrt{0.20}} = \mathbf{1.12\times}$ when adjacent buffered tokens hit the same slot, while keeping single-cue fidelity $\frac{1}{1 + 0.20} = 83\%$.
