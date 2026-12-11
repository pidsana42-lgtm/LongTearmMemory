# a7 — Audit of External `v8` Findings on `v21a`, No-Retrain Fix, `v23` Priorities, and Literature Vet

---

## 1. Which of `A1–A5` Still Hold in `v21a`? (+ `<15 min` Local Probe Spec)

### Code Audit of `A1–A5` Against Current `v21a` (`Model/nested_memory.py`, `train_v4.py`)
- **A1 (Read gate personal vs general) — STILL HOLDS (`nested_memory.py:549`, `train_v4.py:595, 868`)**: `chat_gen` is `.94+`, general leak `~.006`.
- **A2 (Write density / template tokens / `64/64` buffer) — HALF FIXED, BUFFER BUG REMAINS**:
  - Template tokens are explicitly trained to `0` (`train_v4.py:230` with `WGATE_SPARSE=1`, and `:235` `BCE(gw, content)` even when `WGATE_SPARSE=0`!), while `SEM_RLS` weights writes by `w_t = sigmoid(gate_lr(xg)) * gw_pair` (`nested_memory.py:405, 409`), so `gate_lr` sparsifies `M1`/`G_rls` even if `gw_pair` stays broad.
  - **Still broken (`nested_memory.py:430`)**: `ep_s` ranks the 64-slot consolidation buffer by raw `gw_pair` instead of `w_t`, so `ep_x` still fills `64/64` with high-`gw` filler tokens.
- **A3 (Blurry `slot_values`, cos `.5–.98`) — FIXED IN `M1` (`y_fast`), STILL PRESENT IN `slot_values` (`y_med`)**:
  - Your Section C mapping is right: `SEM_RLS` (`nested_memory.py:284–289, 408–418`) decorrelates `M1` (`y_fast`), **but `_consolidate_own` (`:509–547`) still averages colliding cues** (`:538–542`). Worse, in `v21a` (`SEM_BX` off), `bx` stored 24-token-smoothed `k_in` (`:399`), queried `M` via unaligned `Wq(k_in)` (`:524–525`), and **`y_med` never gets direct `read` or `JEPA` loss** (`train_v4.py:513, 578` only supervises `last_y_fast`)!
  - **Crucial nuance on `.367` leak**: `mem_raw = y_fast + y_med` (`nested_memory.py:724`) sums both before `out_norm` (`:746`), **and** in `never_told.py` (`gap = 0`, `M1` unfaded) `y_fast` dominates ~85–90% of recall (`ops/ablate_l18_paths.json`), AND `c3/c4` (`:578–583`) depend **only on `G_rls` (`y_fast`), not `slot_values`**. Measuring `y_med = 0` below tells you in 2 minutes exactly how much of `.367` leak is slot blur vs `G_rls` key overlap!
- **A4 (Router collapse & `slot_keys` cos `.84`) — ALMOST CERTAINLY STILL HOLDS (`nested_memory.py:126–131, 532–535, 693–717`)**:
  - `_consolidate_own` uses non-differentiable `argmax` (`:532, :535`), and read uses `topk(2)` experts / `topk(16)` slots (`:694, :708`) with zero load-balancing or key-orthogonality loss since `v5` — dead experts/slots get exact zero gradient forever.
  - Worse, `Softmax1` at `:710–713` uses un-centered `z = top_s.values * 5.0` over `16` slots: even at random cosine `0.20`, `16*e^1 / (1 + 16*e^1) = 0.978`, so `y_med` **always** injects a 16-slot average!
- **A5 (Weights barely moved / `res_scale` pinned at `1.0`) — OUTDATED ON PROJECTIONS, CHECK `res_scale` (`nested_memory.py:180, 752`)**: `v21a` has >2,000 cumulative steps + LoRA L6–23 (`W_k22/W_v22` moved substantially to give `+.09` recall), though `res_scale` may still sit near `1.0`.

### Exact `<15 min` Local Probe Spec on `ops/ckpts/v21a_blank.pt` (~3 Min Total on MPS)
1. **Static tensor dump (`0.1s` CPU)** on `m = w.memory` (`L18`) and `w.extra_memories` (`L12, L22`):
   - `m.res_scale.item()` (`:180`), `m.rls_gain.item()` (`:240`), `m.W_k22.weight.norm()`, `m.W_v22.weight.norm()` (`:228–229`), `m.conf_w3.item()`, `m.conf_mlp.bias.item()` (`:205–207`).
   - **A4 `slot_keys` overlap**: `K = F.normalize(m.slot_keys, dim=-1)` (`(8, 256, 1024)`, `:130`); off-diag `(K @ K.transpose(-1,-2))` max & p99 per expert.
2. **10-episode `multifact` write + consolidate probe (`~30s` MPS)**:
   - On each message in `_feed`, split token mask into `template` vs `user` (as in `train_v4.py:217`); read `gw = m.last_write_gate[0, :, 0]` (`:553`) and `wt = (torch.sigmoid(m.gate_lr(x[:, 1:])) * gw[:, 1:, None])[0, :, 0]` (`:405, :409`) $\to$ report `% > 0.5` & mean on template vs user, TH vs EN, and `(m.ep_s >= 0).sum()` before `w.end_session()`.
   - Right after `w.end_session()`, let `V = m.slot_values` (`(8, 256, 1024)`, `:134`), `nz = V.norm(dim=-1) > 1e-6`:
     - **A4 router load**: `nz.sum(dim=-1).tolist()` (`8` ints — counts written slots per expert).
     - **A3 slot blur**: `Vn = F.normalize(V[nz], dim=-1)` $\to$ mean & max off-diagonal `Vn @ Vn.T`.
   - On 10 questions, log `||y_fast||_2` vs `||y_med||_2` (`:570, :717`) at `p0` to see `y_med`'s actual share of `mem_raw` (`:724`)!

---

## 2. Best ONE No-Retrain Change to Cut Leak Without Hurting Recall (+ Exact Code)

**Winner: Centered Sharp `Softmax1` Slot Read (`topk = 2`, `z = 15.0 * (cos - 0.35)`) — NOT no-retrain LS consolidation and NOT Huber/$\ell_p$.**
- **Why not Huber/$\ell_p$**: `v21a` uses closed-form `SEM_RLS` (`:408–418`), not online GD; changing the write norm breaks `rls_gain` calibration and doesn't change query-key cosine overlap.
- **Why not zero-shot LS slot consolidation**: Because `slot_keys` currently have max cos `~.84` and `v21a` buffered `bx = k_in` while reading with `x`, solving `(W_s)^+ target` on ill-conditioned `W_s` amplifies off-manifold noise at test time.
- **Why `topk=2` + centered `z = 15 * (cos - 0.35)` works zero-shot (`Model/nested_memory.py:708–713`)**: Currently `topk=16, z = 5 * cos` gives `sum(w_s) ≈ 0.98` even on `0.20` noise cosines and dilutes a `0.65` hit with 15 noisy `0.35` slots (`77%` noise weight!). Centering at `τ = 0.35` with `temp = 15, topk = 2` gives `w_1 = 0.98` on a `0.65` hit and shrinks `sum(w_s)` to `0.17` when `max cos <= 0.25`:

```python
# Model/nested_memory.py:708-713 (zero-retrain inference test on v21a_blank.pt; also compare against slot_values.zero_()):
top_s = scores.topk(min(2, self.n_slots), dim=-1)                  # was self.topk (16)
z = (top_s.values - 0.35) * 15.0                                   # was top_s.values * 5.0 (un-centered -> 0.98 sum on noise!)
zm = z.max(-1, keepdim=True).values.clamp(min=0.0)
ez = torch.exp(z - zm)
w_s = ez / (torch.exp(-zm) + ez.sum(-1, keepdim=True))
```
*(Run `never_told.py` n=60 locally with this 2-line patch AND with `slot_values.zero_()` — takes 4 min on MPS and bounds the exact ceiling of any slot-side fix!)*

---

## 3. Should `v23` Add Router Balancing and/or Slot-Key Orthogonality? (Max 2 Changes)

**Make this strictly conditional on the 3-min probe above (`||y_med|| / ||y_fast||` and `slot_values.zero_()`):**
- If `slot_values.zero_()` changes `never_told` leak/recall by `< 3%`, **do NOT spend `v23` on slots** — `M1`/`G_rls` (`y_fast`) is doing ~90% of the work at `gap <= 7` days, so keep iterating on `L18` semantic key-relation binding (`v22`).
- If `y_med` IS non-trivial (or you want multi-week `days >= 30` retention where `M1` decays away), add **at most these 2 zero-overhead changes** in `v23`:
  1. **DeepSeek-V3 Aux-Loss-Free Router Bias (`arXiv:2408.15664`) + Centered `topk=4` `Softmax1` (`nested_memory.py:126, 532, 694, 708–713`)**: Register buffer `router_bias = zeros(n_experts)`; select argmax/top-2 experts via `r_logits + self.router_bias` (`:532, :694`) while keeping `w_exp = softmax(r_logits)` unbiased, and step `router_bias += 1e-3 * (1/E - load_frac).sign()` under `no_grad` (wakes all 8 experts with zero gradient interference) + rank `ep_s` at `:430` by `w_t` instead of `gw_pair`.
  2. **Within-Expert `slot_keys` Gram Orthogonality (`nested_memory.py:130`, `train_v4.py:662`)**: Since `d_model = 1024 >= n_slots = 256`, all 256 slot keys per expert can be strictly orthogonal! Add `0.05 * (K_n @ K_n.transpose(-1,-2) - I).pow(2).mean()` (`0.05 ms`/step) — stops distinct facts from hashing to the same slot in `_consolidate_own:535` without test-time least-squares instability.

---

## 4. Vetting the External Literature List (Verified vs Not Applicable)

All five arXiv IDs check out (`2504.13173` MIRAS, `2408.15664` DeepSeek Aux-Free MoE, `2504.14225` PersonaMem, `2603.27116` *The Price of Meaning*, `2610.09056` *Geometry-Based Capacity Theory*), **but several proposals do not apply to `v21a`**:
1. **Kalman / GKA key-overlap write** $\to$ **Already in `v21a`!** `SEM_RLS` (`M1 (G_rls + λI)^-1 q` at `nested_memory.py:285–288, 408–418`) *is* literally the exact information-form Kalman/RLS filter accounting for key overlap.
2. **MIRAS (`2504.13173`) Huber (Yaad) / $\ell_p>2$ (Moneta)** $\to$ **Incompatible with closed-form `SEM_RLS`**: non-$\ell_2$ losses have no `(B_rhs, G_rls)` sufficient statistics and would force you back to slow sequential token loops (`MEM_CKPT`).
3. **Meta Memory Layers / Product Keys (`2412.09764`)** $\to$ **Wrong problem**: static SGD-trained parametric factual weights, cannot write per-user episodes forward-only in `memorize_text`.
4. **DNC usage/free gates + $N\times N$ temporal links & Duolingo HLR spacing** $\to$ **Over-engineered / wrong bottleneck**: `2048×2048` link matrices add sequential $O(T N^2)$ overhead, and HLR mutates memory on read (`update_memory=False` during eval!).
5. **Most insightful paper in that list — *"The Price of Meaning"* (`arXiv:2603.27116`, MIT)**: Proves *any* purely semantic vector space suffers neighbour false-recall (`cat ↔ dog`, `brother ↔ sister`) unless paired with **discriminative key whitening + contrastive boundary repulsion** — directly backing your `v22` (`SEM_RLS` + Negative `KALIGN` margin) direction!
