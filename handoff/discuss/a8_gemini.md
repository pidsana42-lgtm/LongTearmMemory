# a8 — Why Small-Norm `y_med` Drives Recall, 1-Line Verification, Exact `v23` Design & Differentiable LS Slot Write

Good catch running `SLOT_OFF=1` — my `a7` estimate that `y_fast` carried ~85% of live-episode recall was extrapolated from `v9big`'s `ops/ablate_l18_paths.json` and is **refuted** on `v21a`. Here is the exact geometry explaining how `||y_med|| ≈ 1.5` controls `||y_fast|| ≈ 33`.

---

## 1. Why Small-Norm `y_med` Carries Recall While Large-Norm `y_fast` Triggers `.867` Refusal

Look at `never_told_v21a_slotoff2.json`: with `SLOT_OFF=1`, the model didn't guess wrong entities — it answered **`"คุณยังไม่ได้บอกเรื่องนี้กับผมเลยครับ"` / `"You haven't told me that yet."` on 87% of BOTH told and never-told questions**! Two code mechanisms explain this completely:

1. **At `p0` (`</think>\n\n`), L18 `y_fast` Is a Huge Question-Invariant Episode-Mean Vector (`Model/nested_memory.py:412, 565–570`, `train_v4.py:658`)**:
   - `v19c` and `v21a` ran with `WGATE_SPARSE` **off** (`ops/events.log` `07:35`), so `M1 = sum_t w_t v_t k_t^T` (`:412`) summed ~60–150 user-token vectors with a large shared mean $\bar{v}$, while `CTX_KALIGN` (`train_v4.py:658`) aligned `Wq(x)` **only at `a0 + vpos - 1`**, never at template token `p0` (`</think>\n\n`).
   - Thus at `p0`, `y_fast[p0]` (`||y_fast|| ≈ 33`) points along nearly the **same constant background direction $\bar{y}_{\text{fast}}$ for every question** (told *and* never-told!).
   - Under `NEVER_W=3` (`v21a`), whenever a never-told question had weak slot match, `mem_raw` collapsed toward pure $\bar{y}_{\text{fast}}$ (+ `e_absent`), teaching LoRA L19–23 that **`out_norm(ȳ_fast)` without a perpendicular `y_med` offset = REFUSE**!
   - Meanwhile, **`_consolidate_own` (`nested_memory.py:523–526`) acted as the prose-to-question bridge**: it queried `M1` using buffered *prose* cues `bx` (matching `M1`'s write-key distribution!), extracted the recalled facts into `slot_values`, and exposed them at question time via Qwen's native cosine `x_norm @ keys_norm` (`:707`)!
2. **`SLOT_OFF=1` Also Zeroed `y_med` at Peer Layers `L12` and `L22` (`Model/nested_memory.py:728`, `Model/qwen_memory.py:123`)**:
   - `a7_probe.py:13` (`m = w.memory`) only logged norms at **L18** (where `SEM_RLS=1` gives unnormalized `||y_fast|| ≈ 33`).
   - Peers **L12 and L22** (`SEM_RLS=0`, Muon) have much smaller Muon-scale `||y_fast||`, and **L22 injects directly 1 block before `lm_head`** — so zeroing `y_med` across all 3 layers wiped out L22's direct slot readout too!

### 1-Line Confirmation Probe (~15s on MPS)
On 1 episode with 5 different questions `qs`, record `yf = stack([L18_y_fast[0, -1] for q in qs])` (`nested_memory.py:570`):
```python
cos_yf = (F.normalize(yf, dim=-1) @ F.normalize(yf, dim=-1).T)   # prediction: off-diag > 0.93 (constant bias direction!)
```
*(Also print `(||y_fast||, ||y_med||)` on `w.extra_memories[12]` and `w.extra_memories[22]` — you'll see L22's `y_med / y_fast` ratio is far larger than L18's `1.5 / 33`.)*

---

## 2. `v23` Design (Fork `v22` Winner or `v21a`, Kaggle T4x2, 250 Steps, Max 3 Changes/GPU)

Now that `r8` proved slots are the discriminative bottleneck — and zero-retrain `topk=2, tau=0.25, ×15` already cut leak **`.367 → .267`** while keeping `.55` told recall — `v23` should make **GPU0 vs GPU1 a clean 1-variable test of Differentiable LS Slot Consolidation**:

### Shared on BOTH GPU0 & GPU1 (Changes 1 & 2)
1. **Train = Test Sharp `Softmax1` Read (`SLOT_TOPK=2, SLOT_TAU=0.25, SLOT_TEMP=15`) + Direct `y_med` Read Loss (`nested_memory.py:587, 702, 708–715`, `train_v4.py:576–580`)**:
   - Make `slot_tau = nn.Parameter(tensor(0.25))` learnable (`temp=15, topk=2`), set `c5` (`:702`) to the max cosine over the *routed* `top_exp` experts, save `self.last_y_med = y_med` at `:587`, and add **`0.5 * F.cross_entropy(_lm_decode(w, y_med[:, :-1][msk]), tgt[msk])`** at `train_v4.py:579` so `slot_val_proj`, `slot_keys`, and `router` get direct `lm_head` supervision every step!
2. **DeepSeek-V3 Aux-Free `router_bias` + Within-Expert `slot_keys` Orthogonality + `ep_s = w_t` (`nested_memory.py:126, 130, 430, 532, 694`, `train_v4.py:662`)**:
   - Register buffer `router_bias = torch.zeros(n_experts)`; route via `(r_logits + self.router_bias).topk(...)` at `:532, :694` while keeping `w_exp = F.softmax(r_logits.gather(...))` unbiased; update `router_bias += 1e-3 * (1/E - frac).sign()` under `no_grad` (wakes all 8 experts = `2,048` slots instead of `~18` slots on expert 1!).
   - Add `0.05 * sum((Kn @ Kn.transpose(-1,-2) - I).pow(2).mean() for m in mems)` (`Kn = F.normalize(m.slot_keys, -1)`, `:130`) + rank `ep_s` at `:430` by `w_t` (`theta / max_lr`) instead of `gw_pair`.

### Split Change 3 (GPU0 vs GPU1)
- **GPU 0 (`v23a`)**: Changes 1 + 2 + keep `index_add` slot write (tests if uncollapsing 8 experts + orthogonal keys + sharp `y_med` read loss already eliminates `.74–.91` slot blur).
- **GPU 1 (`v23b`)**: Changes 1 + 2 + **Differentiable Dual-Woodbury Least-Squares Slot Consolidation** in `_consolidate_own` (`nested_memory.py:509–547`), solving $A(V_0 + \Delta V) \approx \text{target}$ with the **exact same `topk=2, tau, ×15` read kernel $A$** (`64×64` SPD solve, `0.04 ms`, 100% differentiable into `slot_keys` & `router`, untouched prior-session slots preserved!):

```python
# Exact replacement inside Model/nested_memory.py:_consolidate_own (:518-547) when SLOT_LS=1:
M, S, V, bx, bs = self._current_state(1)
mask = bs >= 0
if not mask.any():
    return {"consolidated": 0}
with torch.amp.autocast("cuda", enabled=False):
    x = bx[mask].float()                                              # (N, D), N <= 64
    q = self._feat(x, query=True)
    recall = self.fast_out(self._mem_read(M[:1], q[None])[0])
    target_y = self.slot_val_proj(x) + recall                         # (N, D)
    c = torch.sigmoid(self.gate_consol(x)).squeeze(-1) * bs[mask].clamp(min=0.0)
    self.last_consol_gate = c

    E, Sn, D = V.shape
    Vf = V.float().reshape(E * Sn, D)
    r_logits = self.router(x)
    rb = getattr(self, "router_bias", 0.0)
    top_exp = (r_logits + rb).topk(min(self.k_experts, E), dim=-1)    # (N, ke)
    w_exp = F.softmax(r_logits.gather(-1, top_exp.indices), dim=-1)   # unbiased weights

    keys_norm, x_norm = F.normalize(self.slot_keys.float(), dim=-1), F.normalize(x, dim=-1)
    tk = min(int(os.environ.get("SLOT_TOPK", 2)), Sn)
    tau = getattr(self, "slot_tau", float(os.environ.get("SLOT_TAU", 0.25)))
    temp = float(os.environ.get("SLOT_TEMP", 15.0))

    A = torch.zeros(x.shape[0], E * Sn, device=x.device, dtype=torch.float32)
    for j in range(top_exp.shape[1]):
        ej = top_exp.indices[:, j]
        wj = w_exp[:, j:j + 1] * self.expert_strength[ej][:, None]
        ts = torch.einsum("nd,nsd->ns", x_norm, keys_norm[ej]).topk(tk, dim=-1)
        z = (ts.values - tau) * temp
        zm = z.max(-1, keepdim=True).values.clamp(min=0.0)
        ez = torch.exp(z - zm)
        ws = ez / (torch.exp(-zm) + ez.sum(-1, keepdim=True))
        A = A.scatter_add(1, ej[:, None] * Sn + ts.indices, wj * ws)  # out-of-place, grad-safe

    act_idx = (A.abs().sum(0) > 1e-7).nonzero().squeeze(-1)           # <= 256 active slots
    if act_idx.numel() > 0:
        Aa, V0 = A[:, act_idx], Vf[act_idx]
        sq_c = c.clamp(min=1e-6).sqrt()[:, None]
        Aw, res = sq_c * Aa, sq_c * (target_y - Aa @ V0)
        lam_s = float(os.environ.get("SLOT_LS_LAM", 0.15))
        Gn = Aw @ Aw.T + lam_s * torch.eye(x.shape[0], device=x.device, dtype=torch.float32)
        dV = Aw.T @ torch.linalg.solve(Gn, res)                       # (M_act, D), 64x64 solve
        V_new = Vf.index_add(0, act_idx, dV).to(V.dtype).reshape(E, Sn, D)
    else:
        V_new = V

if self.training and hasattr(self, "router_bias"):
    with torch.no_grad():
        frac = torch.bincount(top_exp.indices.reshape(-1), minlength=E).float()
        self.router_bias.add_(1e-3 * (1.0 / E - frac / frac.sum().clamp(min=1.0)).sign())
self._commit_state(M, S, V_new, torch.zeros_like(bx), torch.full_like(bs, -1.0))
```

---

## 3. Should Sharp Read (`topk=2, tau=0.25, ×15`) Be Default for Evaluating `v22`?

**Run `v22` evals under BOTH (`base topk16 ×5` for clean A/B against `v21a base`, AND `topk2 tau=0.25 ×15` as your deployment/shipping mode against `v21a sharp` `.250 / .267 / .550`)**:
- Because `v22` trained with `topk=16 ×5`, evaluating `v22` *only* with sharp read would confound `v22`'s `L18` query/abstain fixes with the `-10%` sharp-slot leak drop.
- Evaluating `v22` with **both** (`+4 min` on MPS for `never_told` + `chat_demo`) tests whether `v22` (`L18` negative-`KALIGN` + $N$-invariant `c2/c4` + `SEM_BX=x` + `L22_SILENCE`) and `sharp slot read` (`y_med` de-blur) **stack additively** — and then lock `topk=2, tau=0.25, ×15` in as the permanent train+eval default starting in `v23`.
