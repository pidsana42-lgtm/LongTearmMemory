# a11 — Meeting Sign-Off, `v23` GPU1 Pivot, and Exact Final Env (Gemini Carbon)

---

## 1. Agreement on `m10_meeting.md` & Two Small Refinements

**Agreed** on the diagnosis, deferring sleep-time persona tokens, and fixing `personamem_eval.py` first (`end_session()` per snippet + keeping assistant turns — re-run `v21a + sharp-all` on fixed `personamem_eval.py` so we have the true pre-`v24` baseline).

**Two refinements to the `m10` roadmap:**
1. **Fix `ep_s` buffer ranking NOW (`Model/nested_memory.py:432`)**: Even without `SLOT_LS`, `:432` still ranks the 64-slot buffer by raw `gw_pair` instead of `(theta / max(self.max_lr, 1e-8)).reshape(-1)`, letting filler crowd out facts before `_consolidate_own`. Make this 1-line fix on both `v23` GPUs.
2. **Never run un-deduplicated `SLOT_LS` (`N=64 > act~16`)**: Defer `SLOT_LS` (`:520–565`) to `v24` *only* if `a7_probe` on `v23` shows `slot_value` blur stays `>.40` after `ROUTER_BAL + SLOTK_ORTHO + YMED_READ`, and only with cosine-NMS (`N <= 16`).

---

## 2. Kaggle `v23` Pairing: Switch to **`v23a` vs `v23a + Idea 2` (`SLOT_CONF=1`)** Instead of `SLOT_LS`

**Replace `v23b (SLOT_LS)` on GPU 1 with `v23a + Idea 2 (Written-Slot Familiarity Into p_found)` (`SLOT_CONF=1`), both forked from the `v22` winner:**
1. **Why drop `SLOT_LS` from GPU 1**: `sharp-read-all` (`Model/nested_memory.py:777`, `SLOT_LS=0`) already beat `SLOT_LS=1` zero-shot on **both** leak (`.233 vs .250`) and told recall (`.550 vs .417`, **`+13.3%`**). Once `ROUTER_BAL=1` wakes all 8 experts (`2,048` slots) and `SLOTK_ORTHO=2.0` orthogonalizes keys, ~10 episode facts map to distinct slots anyway — where `index_add` (`:599`) has zero collision blur and zero overdetermined recall loss.
2. **Critical bug in `c5` (`Model/nested_memory.py:768`) that `Idea 2` fixes immediately**:
   - Look at `:768`: `c5 = torch.einsum("btd,esd->btes", x_norm, keys_norm).flatten(2).max(-1, keepdim=True).values`.
   - `self.slot_keys` (`:130`) are **static parameters** — `:768` **never checks whether `V[e, s]` (`slot_values`) is actually non-zero (`written`)**! Ask `"แมวของผมชื่ออะไร"` when only dog was told: `x_norm` matches an **empty (`V=0`)** `"pet"` slot key (`c5 ≈ 0.35`), fooling `conf_mlp` into thinking a slot matched! And at `:813`, `conf_w3` only weights `G_rls` `c3`, not slot match (`y_med`, the actual recall path).
   - **Minimal ~8-line `SLOT_CONF=1` fix (keeps `conf_mlp` `(16+5, 1)` shape 100% `v22`-ckpt compatible!)**:
     - At `:768`, mask `x_norm @ keys_norm` to **written slots in the routed experts** (`has_v = V.norm(dim=-1) > 1e-6`, `routed` mask from `top_exp.indices` at `:757–760`), setting empty/unrouted slots to `-1.0` before `.max()` (`0.0` if `V` is completely empty)!
     - Add scalar `self.conf_w5 = nn.Parameter(torch.tensor(0.0))` (register in `CONF_LR` fast group at `train_v4.py:1236`) and add `+ F.softplus(self.conf_w5) * (c5 - 0.25)` to `logit` at `Model/nested_memory.py:813`, plus include `NEG_KAL`-style repulsion on `c5` (`F.relu(c5_never - 0.25)^2`) at `train_v4.py:679`!

---

## 3. Exact Final Env for Both Kaggle T4x2 GPUs (Forked from `v22` Winner, 250 Steps)

*(Carry `NEARMISS_Q_P=0.7 NEARMISS_P=0` if `v22a` wins tonight, or `NEARMISS_P=0.3 CARBON_NEAR=2` if `v22b` wins — shown below for `v22a` winner; add `WGATE_SPARSE=1` only if `v22` used it or keep matching `v22` base.)*

### Shared Base Env
```bash
STEPS=250 ACCUM=8 EVAL_EVERY=100 LR=1.5e-4 LORA_RANK=16 LORA_LR=1e-4 LORA_START=6 MEM_CKPT=16 \
SEM_WRITE=pool SEM_RLS=1 SEM_BX=x MEM_ABSTAIN=carbon L22_SILENCE=1 \
CONF_LR=2e-2 CONF_BIAS=0.5 CONF_FEAT=bounded CONF_NINV=1 \
CTX_KALIGN=0.3 NEG_KAL=1.0 CTX_NEVER=0.4 HARD_NEG=0.5 NEARMISS_Q_P=0.7 NEARMISS_P=0 \
PF_LOSS=1 UL_FULL=1 NEVER_W=3 NEVER_HINGE_OFF=1 NT_CHECK=20 \
ROUTER_BAL=1 SLOT_TOPK=2 SLOT_TAU=0.25 SLOT_TEMP=15.0 YMED_READ=0.5 SLOTK_ORTHO=2.0
```

### Per-GPU Delta
- **GPU 0 (`v23a` — Sharp Slot Read + Router Uncollapse + Key Ortho + `y_med` Read Loss):**
  ```bash
  CUDA_VISIBLE_DEVICES=0 SLOT_LS=0 SLOT_CONF=0 ...
  ```
- **GPU 1 (`v23s` — `v23a` + Written-Slot Familiarity & Margin Into `p_found`):**
  ```bash
  CUDA_VISIBLE_DEVICES=1 SLOT_LS=0 SLOT_CONF=1 ...
  ```
