# a4 — Root Cause of the `pf_never` `.132` vs `.921` Anomaly & Minimal Scale-Stable Fix

## 1. Exact Code Root Cause: There Is NO Train/Eval Feature Mismatch

In training, `p_found` on `__NEVER__` was actually **`0.919–0.925`** — **matching eval (`0.921`) to 3 decimal places**. Two code facts explain the entire puzzle:

### A. `.131 / .132` Is an `info / n_ok` Microbatch-Averaging Bug (`train_v4.py:1252, 1267–1270, 1282, 1301–1304`)
1. `"pf_never"` and `"pf_never_fork"` are only inserted into `info_a` on microbatches that sample `__NEVER__` (`train_v4.py:630, 1000–1002`), which occurs on `(1 - mix_mnc) * mix_multifact * CTX_NEVER = 0.75 * 0.45 * 0.40 = 13.5%` of episodes (`train_v4.py:150–156, 968`).
2. Yet `train_v4.py:1282` divides **every** key in `info` by `n_ok` (all `<= 8` non-OOM microbatches in the step), NOT by how many microbatches contained that key!
3. **Verified directly in `ops/pulled/train_log_v20c2.json`**:
   - **s25 & s50** (`1` `__NEVER__` episode out of `n_ok = 7` non-OOM microbatches): `0.925 / 7 = 0.132`, `0.919 / 7 = 0.131`.
   - **Why both runs matched at s25 & s50**: `ops/v20c2/modal_v20c2_job.py:56` passes default `seed=1`, and `train_v4.py:1162–1163` resets `rng = random.Random(1)` from `step=1` on resume, replaying the exact same episode/OOM sequence.
   - **Smoking gun at `s100` (`train_log_v20c2.json:57–59`)**: 7 of 8 microbatches OOM'd (`k_never = n_ok = 1`) $\implies$ the log printed the **true undiluted `pf_never = 0.919` (`== pf_never_fork = 0.919`)** right beside `pf_told = 0.921`! At `s150` (`k_never = 2, n_ok = 8`): `2 * 0.900 / 8 = 0.225`.
   - **Why `pf_never == pf_never_fork`**: No `1e3` feature spike exists. Because `|w| <= 0.006` and `bias = 2.497`, `logit[t] ≈ 2.455` (`sigmoid ≈ 0.921`) is flat across `p0..p0+3` in both train and eval.

### B. Why `conf_mlp` Barely Moved (`|w| = .0024–.0061`, `bias = 2.497`, `conf_w3 = -.0037`)
1. **Hard AdamW + 100-Step Warmup Ceiling (`train_v4.py:1190, 1220–1222`, `modal_v20c2_job.py:56`)**:
   - `conf_mlp`, `conf_w3`, `conf_x`, and `e_absent` are in the base memory group at `lr = 1.5e-4` with 100-step linear warmup `(s+1)/100`.
   - Because AdamW bounds $|\Delta \theta_s| \le \eta_s$, the **maximum possible parameter change from 0 in 100 steps is $\sum_{s=0}^{99} \eta_s = \mathbf{0.00682}$**. `max |conf_mlp.weight| = 0.00606` hit **89% of AdamW's theoretical speed limit**! Moving a logit by `-4.0` over `[0, 1]` features requires `|Δw| + |Δb| ~ 3–4` (~500x larger — the exact `v11k` `ctx_pos` lr starvation from `ops/events.log:29`).
2. **Gradient Cancellation + Template-Token `p0` Blindness (`Model/nested_memory.py:570–578, 706`, `train_v4.py:616, 658, 1019`)**:
   - `__NEVER__` is ~2.3% of QA items (`13.5%` eps $\times$ `1/6` `len(items)` at `:1019`) vs ~97.7% `told` items pushing `logit` up.
   - At `p0` (`</think>\n\n`), `q_hat = norm(Wq(x_p0))` is a chat-template tag (`CTX_KALIGN` at `:658` only aligns `a0 + vpos - 1`, not `p0`!), while user keys in `G_fam` were written on prose tokens — so single-token `c3(p0)` is near zero for both `told` and `never`, while unscaled `c1, c6 = log(norm + 1e-4) ∈ [-9.2, 0]` dominate feature magnitude.

---

## 2. Minimal Fix (~20 Lines Total, Train == Eval Guaranteed)

1. **Fix `info` Logging & Resume Seed (`train_v4.py:1162, 1267–1282`)**:
   - Track `info_cnt[k_] += 1` per key and compute `info = {k_: v_ / info_cnt[k_] ...}` so sparse metrics (`pf_never`, `never_sft`, `kal`) are never divided by `n_ok`; seed with `seed + done_steps` on resume.
2. **Dedicated `CONF_LR = 2e-2` Group + `bias = 0.5` Init (`Model/nested_memory.py:204–207`, `train_v4.py:1190–1205`)**:
   - Put `(conf_mlp, conf_w3)` at `lr = 2e-2, weight_decay = 0.0` and `(conf_x, e_absent)` at `lr = 5e-3` (just like `FACT_POS_LR` at `:1195`), and bypass the 100-step warmup on `conf_mlp`/`conf_w3` (or `lr = 3e-2` with warmup $\implies \sum \eta_s = 1.36$ by s100).
   - Initialize `conf_mlp.bias = 0.5` (`p_found = 0.62`, sigmoid slope `0.235` vs `0.07` at `2.5`; your `pf1` check just proved recall is unaffected).
3. **Question-Pool `c2..c5` via Causal `cummax` + Bounded `[-1, 1]` Squashing (`Model/nested_memory.py:568–582, 706–711`)**:
   - **Do NOT apply `LayerNorm` across the 6 feature channels of a single token** — if all 6 signals drop toward `0` on a miss, per-token `LayerNorm(6)` subtracts their mean and rescales noise back to unit variance (repeating the `out_norm` bug!).
   - Instead, bound each feature with fixed smooth functions (`B=1` eval == train bit-for-bit) and take **causal `cummax` over the prompt** so `p0..p0+3` (`</think>\n\nคุณยัง...`) sees the familiarity of the **actual question entity tokens** (`"brother"`, `"Civic"`), carried in a 1-token buffer across `T=1` decode:
     ```python
     c1 = torch.tanh(0.25 * torch.log(y_fast.norm(dim=-1, keepdim=True) + 1e-2))          # (-1, 1), floor 1e-2
     m_rms = M1.flatten(1).norm(dim=-1)[:, None, None] / math.sqrt(self.d_mem)
     c2 = (h_read.norm(dim=-1, keepdim=True) / (m_rms + 1e-2)).clamp(max=4.0) * 0.25      # [0, 1], 0 when M1==0
     # causal max over prompt tokens so template token p0 inherits the question's peak match:
     c2 = torch.cummax(c2, dim=1).values
     c3 = torch.cummax(c3.clamp(0.0, 1.0), dim=1).values                                  # [0, 1]
     c4 = torch.cummax(c4.clamp(0.0, 1.0), dim=1).values                                  # [0, 1]
     c5 = torch.cummax(c5.clamp(-1.0, 1.0), dim=1).values                                 # [-1, 1]
     c6 = torch.tanh(0.25 * torch.log(y_med.norm(dim=-1, keepdim=True) + 1e-2))           # (-1, 1)
     ```
     *(For `T=1` decode when `not do_write`, take `max` with the cached prefill-end `[c2, c3, c4, c5][:, -1:]`, reset in `reset_memory()` and before each new `generate()`.)*
4. **Enable Your New Flags (`train_v4.py`)**: Turn on `NEVER_W` (`3.0`), `NEVER_HINGE_OFF=1` (and gate L22 by L18's `p_found` so L22 doesn't inject unit-RMS noise on misses), `NT_CHECK=1`, plus sample `CTX_NEVER` on `personal` episodes too so `__NEVER__` runs on ~35–40% of episodes instead of 13.5%.
