# a5 — `v21a` Plan, `SEM_RLS + carbon` Unification Code, GPU1 Choice, and `chat_end` Audit

## 1. `v21a` Config + Minimal Exact Code to Unify `SEM_RLS` & `abstain="carbon"`

**Yes** — if `v19c`'s MPS full eval confirms (`mf_6_8 >= .26`, `direct >= .45`), **`v21a` forked from `v19c` best** with your exact flags (`MEM_ABSTAIN=carbon`, `CONF_LR=2e-2`, `CONF_BIAS=0.5`, `CONF_FEAT=bounded`, `NEVER_W=3`, `NEVER_HINGE_OFF=1`, `NT_CHECK=20`, `CTX_NEVER=0.4`, `PF_LOSS=1`, `WGATE_SPARSE=1`, `NEARMISS_P=0`, `MEM_CKPT=16`, **and keep `CTX_KALIGN=0.3`** — in `v19c`, `flush_sem:426` sets `last_x_in = k_in`, which is what trained `W_k22` to align the 24-token L21 topic pool with `Wq`!) is the right next run, with **three small code fixes**:

### A. Unify `SEM_RLS` + `carbon` (~10 Lines, Zero Extra Buffer or Second `solve`)
In `SEM_RLS`, `_mem_read` (`Model/nested_memory.py:284–289`) **already** solves `(G_rls + rls_lam * I) Z = q` on unit-norm `q` (`(B, T, d_key)`, `||q||_2 == 1` at `:248–256`), and `flush_sem` (`:407–410`) already maintains `_gfam_grad` / `G_rls` while skipping `:660–671` (`do_write=False` at `:557`). Reuse `(G, Z)` directly:

1. **`Model/nested_memory.py:199–240`** (move `self.rls` flag above `:199`, skip `G_fam`, drop the `assert`):
```python
self.rls = os.environ.get("SEM_RLS", "0") == "1"
if self.abstain == "carbon":
    if not self.rls:
        self.register_buffer("G_fam", torch.zeros(d_mem, d_mem, dtype=torch.float32))
    self.fam_lam = float(os.environ.get("FAM_LAM", 0.5))
    ...
# at :236-238, remove `assert self.abstain != "carbon"`:
if self.rls:
    self.register_buffer("G_rls", torch.zeros(self.d_key, self.d_key, dtype=torch.float32))
```
2. **`Model/nested_memory.py:284–289`** (stash `(G, Z)` on 3D `forward` reads):
```python
if getattr(self, "rls", False):
    G = self._gfam_grad if (torch.is_grad_enabled() and self._gfam_grad is not None) else self.G_rls
    A = G + self.rls_lam * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
    Z = torch.linalg.solve(A, q.reshape(-1, q.shape[-1]).T).T.reshape(q.shape)
    if not squeeze and self.abstain == "carbon":
        self.__dict__["_rls_gz"] = (G, Z)
    h = torch.einsum("bij,btj->bti", M1, Z) * torch.exp(self.rls_gain)
    return h[:, 0] if squeeze else h
```
3. **`Model/nested_memory.py:575–580`** (compute `c3, c4` from `(G, Z)` when `self.rls`, and guard `:473, :488` with `and not self.rls`):
```python
if self.abstain == "carbon":
    if self.rls:
        G, Z = self.__dict__.pop("_rls_gz")
        c3 = 1.0 - self.rls_lam * (q * Z).sum(-1, keepdim=True)
        c4 = torch.einsum("bti,ij,btj->bt", q, G, q)[..., None] / (torch.diagonal(G).sum() + 1e-4)
    else:
        # existing G_fam lines 576-580
```

### B. Two Mandatory Stability Tweaks for `v21a`
1. **Split `CONF_LR` for `1024`-dim matrices (`train_v4.py:1208–1212`)**: At `lr = 2e-2`, `conf_x` (`1024×16`, `||x|| = 32`) can swing `conf_mlp(conf_x(x))` by `±6` in 2 steps from prompt text alone! Put `("conf_mlp", "conf_w3", "near_logit", "conf_gate")` at `_cfl` (`2e-2`) and `("conf_x", "e_absent")` at `_cfl * 0.1` (`2e-3`).
2. **Silence peer L22 on L18 misses (`Model/qwen_memory.py:172–182`)**: For `li == 22`, scale L22's memory residual `(mod(h0) - h0)` by `pf` when `self.memory.__dict__.get("_pf_now")` has matching `T` (prevents L22's un-abstained `out_norm` from overwriting L18's `e_absent` right before `lm_head`).

---

## 2. GPU1 on T4x2: Skip `v18 + MEM_CKPT` Control — Run `v21b` (`NEARMISS_P=0.5`)

**Use GPU 1 for `v21b` (`v21a + NEARMISS_P=0.5 + familiarity-gated CARBON_NEAR`), NOT a `v18 + MEM_CKPT` control** (unless `v19c` MPS full eval unexpectedly fails to beat `v13c`):
- **You already have an internal zero-OOM control**: `v19c` (`pool + SEM_RLS`) and `v19m` (`single + Muon`) ran in the **exact same `fp16 + MEM_CKPT=16 + 0 OOM` environment**, and `v19c` beat `v19m` everywhere (`direct .531 vs .469`, `para .487 vs .372`, `mnc .542 vs .417`, `copy .875 vs .500`). Meanwhile `v13c` already had ~260 non-OOM `bf16` steps and plateaued at `direct .391 / mf_6_8 .206`.
- Running **GPU 0 = `v21a` (`NEARMISS_P=0`)** vs **GPU 1 = `v21b` (`NEARMISS_P=0.5`, gating `near` at `Model/nested_memory.py:730` by `sigmoid(near_logit + 2.0 * c3)` so `c3 ≈ 0` unrelated misses inject `~0` crosstalk)** tests both shippable targets in parallel.

---

## 3. `chat_end = .5` on `v19c`: Noise (`n=6`) + One Real Bug in `flush_sem`

1. **Quantization noise (`train_v4.py:1043`, `modal_v18_job.py:61`)**: `chat_n=6` means `.5` is `3/6` (`±1–2` items = `±.17–.33`, which alone penalized `score` by `0.3 * 0.5 = 0.15`, pulling `.756 → .606`). Wait for `chat_check(n=40)` in the running MPS eval to judge magnitude.
2. **Real bug in `flush_sem` hurting post-`end_session()` slot recall (`Model/nested_memory.py:393` vs `515–528`)**:
   - `eval_chat_return.py:78, 99–100` calls `w.end_session()` (`consolidate()`) + `forget(days)` and `3–7` `write=True` chitchat/general turns (`:88, :96`) before `ask`.
   - In `flush_sem:393`, `bx_src = k_in[:, :-1]` stores **`x + W_k22(kz)`** into the episodic buffer `ep_x` (`bx`).
   - Then `_consolidate_own` (`:515–528`) queries `M` via `Wq(k_in)` and **routes long-term slots via `router(k_in)` and `sims(k_in, slot_keys)`**, whereas at `ask` time (`forward:674, 679`), slot read routes via **plain L18 `x`** (`router(x)`, `sims(x, slot_keys)`)! In `v19c` (`sem="pool"` over 24 tokens), `W_k22(kz)` shifts `k_in` further from single-token `x` than in `v19m` (`sem="single"`), causing slot-address mismatch after `M` decays across the 3–7 chitchat turns (`rls_lam = 1.0` at `:239` also attenuates a single faded fact `w_t / (w_t + 1.0)` more than Newton-Schulz-normalized Muon).
   - **1-line fix (`Model/nested_memory.py:393–395`)**: Set `bx_src = x[:, :-1]` (if `shift_key` else `x`) so consolidation cues match read-time `x` space.
