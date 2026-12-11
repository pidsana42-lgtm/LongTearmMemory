# a6 — Fixing `.367` Neighbour Leak, Diagnosing `v21b`, and Exact Next T4x2 Pair

First: **`v21a` (`direct .482`, `para .422`, `mf_4_5 .409`, `mf_6_8 .272`, `told_recall .567`, 100% of multi-token entities intact in `chat_demo`)** confirms `L21 pool + SEM_RLS` solved multi-token splitting and lifted multi-fact recall well past `v13c`.

---

## 1. Why `leak = .367` (`"cat → Mango"`, `"brother → Laura"`) AND Why `"jogging?"` False-Refused

`SEM_BX=x` (`Model/nested_memory.py:393`) only fixes `ep_x` for `slot_values` (`y_med`) — it **cannot** fix `c3/c4`, which read `G_rls` (`:578–583`). Three exact code bugs in `Model/nested_memory.py` + `train_v4.py` cause both errors:

1. **`torch.cummax` Computes Logical `OR` Across Prompt Words (`Model/nested_memory.py:721`)**:
   - `pk = torch.cummax(pk, dim=1).values` takes the max over **all** prompt tokens `0..T-1` (`"<|im_start|>user\nแมวของผมชื่ออะไร..."`).
   - Even when `"แมว"` (`cat`) or `"brother"` has **low** `c3`, subsequent shared relation/pronoun tokens (**`"ชื่อ"`**, `"ของผม"`, **`"name"`**, `"my"`) match the exact key token `t-1` (`"ชื่อ"` before `"มะม่วง"`, `"my"`/`"is"` before `"Laura"`), and **`cummax` latches that single-word hit all the way to `p0..p0+3`**!
2. **Zero Contrastive Key Repulsion on Hard Negatives (`train_v4.py:648, 994–995`)**:
   - `CTX_KALIGN` (`:648`: `if kal is not None and val and not never`) **never runs on `never=True`** (`:994` doesn't even pass `kal=kal`!), and on told items `:658` only aligns `a0 + vpos - 1`, **not `p0`**.
   - Meanwhile `PF_LOSS` (`:629`) puts `133x` higher LR on `conf_mlp` (`2e-2`) than on `Wq/Wk/W_k22` (`1.5e-4`), so `Wq("แมวของผมชื่ออะไร")` and `Wk("...หมา...ชื่อมะม่วง")` are never pushed apart (`W_k22` at `:387` isn't forced to weight `"หมา"` 7 tokens back over `"ชื่อ"` at `t-1`).
   - Also, unlikelihood (`:641`) only penalizes `p0:p0+1` (`"คุณ"`/`"Your"`), putting **zero penalty** on emitting `"มะม่วง"` / `"Laura"` mid-sentence!
3. **`1/√N` and `1/N` Load Shrinkage in `c2, c4` Under `SEM_RLS` (`Model/nested_memory.py:576, 583`)**:
   - Under `SEM_RLS`, `h_read = M1 (G + λI)^-1 q` (`:288`) is **already $O(1)$ across fact count $N$**, while `||M1||_F` grows $O(\sqrt{N})$ and `tr(G)` grows $O(N)$.
   - Dividing by `||M1||` in `c2` (`:576`) and by `tr(G)` in `c4` (`:583`) makes **`c2 ∝ N^{-1/2}` and `c4 ∝ N^{-1}`** — so **3-fact chats (`N=3`) never refuse (`cat → Mango`), while 7-fact chats (`N=7`) over-refuse told facts (`"where do i go jogging?"` at `chat_demo_v21a.json:104`)**!
   - *(Bonus checkpoint-selection bug: `v21a` at **s100** had `refusal .50, leak .00` (`r6:11`), but `score(c)` (`train_v4.py:1029–1044`) ignores `nt_refusal`/`nt_leak`, so `blank.pt` overwrote s100 with higher-leak s250!)*

### Minimal Relation-Specific Fix (~18 Lines)
- **A (`Model/nested_memory.py:576, 583`) — Make `c2, c4` $N$-invariant when `self.rls`**:
  ```python
  c2 = torch.tanh(0.5 * h_read.norm(dim=-1, keepdim=True)) * 4.0   # *0.25 at :720 -> [0, 1), independent of N
  qGq = torch.einsum("bti,ij,btj->bt", q, G, q)[..., None]
  c4 = qGq / (qGq + self.rls_lam * qn2)                            # [0, 1), no / tr(G) !
  ```
- **B (`Model/nested_memory.py:721` + `train_v4.py:658`) — Drop global `cummax`; read composed query at `p0` & question-end**:
  - At `train_v4.py:658`, compute `CTX_KALIGN` at **both `p0` and `a0 + vpos - 1`** so `Wq(x_p0)` itself carries the full bound `(entity + relation)` query!
  - At `Model/nested_memory.py:721`, replace `torch.cummax(pk, dim=1).values` (which latches single-word `"ชื่อ"`/`"name"`) with a **3-token local pool `F.avg_pool1d` / `max_pool1d(kernel_size=3)`** at prefill (and cache `pk[:, -1:]` for `T=1` decode only).
- **C (`train_v4.py:641, 648, 994`) — Negative Key Repulsion on `__NEVER__` + Full-Span Unlikelihood**:
  - Pass `kal=kal` to `__NEVER__` at `:994`. When `never and kal is not None`:
    ```python
    q_nev = m0._feat(x_q[0, [max(0, p0 - 4), p0]], query=True)     # question-end + p0
    K = m0._feat(X_w, query=False)
    kal_l = 2.0 * F.relu((K @ q_nev.T).max(0).values - 0.25).pow(2).mean()
    ```
    This directly forces `W_k22`/`k_score` (`:380`) to bind **`"หมา + ชื่อ"`** rather than bare `"ชื่อ"`, pushing `cos(q_cat_name, k_dog_name) <= 0.25` in `G_rls`!
  - When `never and near_val is None` (`:641`), compute `lp0 = F.log_softmax(out_m.logits[0, p0:-1].float(), -1)` across **all refusal positions**, not just `p0:p0+1`.

---

## 2. Why `v21b` (`NEARMISS_P = .5`) Had Lower Refusal (`.15`) & Higher Leak (`.25`)

**Real mechanism conflict (not just `n=20` noise):**
1. **`v21b` trained on `"ไม่ได้บอก X แต่เคยบอกว่า Y"` WITHOUT `near_vec` (`r6:5`)**: When `miss` is pure `e_absent` (`Model/nested_memory.py:737`), `miss` carries **zero information about `Y`**. To minimize CE loss on `Y`'s tokens in Clause 2, the model **had to keep `p_found` high (`→ 1.0`) on near-miss questions** so `hit` (`Y`) could pass through L18 — directly fighting `PF_LOSS` (`:629`) and teaching the model to leak `Y`!
2. **Eval classifier caveat (`never_told.py:22–28`)**: Any `"not X, but Y"` output that paraphrases the refusal outside the exact `REFUSE` substring list while naming `Y` is scored as **`leak_told`**.

---

## 3. Exact 2 Configs for Next 6h Kaggle T4x2 Run (Forked from `v21a s250 blank`, 250 Steps)

**Modify your GPU0 / GPU1 slightly** — `SEM_BX=x + L22 silencing` alone on GPU0 will **not** fix `leak = .367` unless paired with the relation-key fixes (`1A–1C` above), because L22 silencing (`_pf_now`) never even triggers when `"cat"` has `p_found > 0.8`!

Put **Shared Fixes** on **both** GPUs:
- `SEM_BX=x` (`nested_memory.py:393`), **L22 silencing** (`qwen_memory.py:173–179`), **$N$-invariant `c2/c4`** (`:576, :583`), **no global `cummax`** (`:721`), **told `KALIGN` on `[p0, vpos]` + `__NEVER__` Negative `KALIGN` margin `0.25`** (`train_v4.py:648–661, 994`), and **`+ 0.15 * (nt_refusal - nt_leak)` inside `score(c)`** (`:1043`).

Then split GPU0 vs GPU1 cleanly:
- **GPU 0 (`v22a` — Pure Relation-Specific Abstain, Safe Winner)**:
  - `NEARMISS_P = 0` (**pure refusal targets**), **BUT sample the hard entity/relation-swap questions from `ep["never_told"]` 70% of the time paired with `REFUSAL_TH/EN`** (`train_v4.py:973`: use `nt_q`, ignore `"but told Y"` answer!) + full-answer unlikelihood (`p0:-1`).
  - *Why*: Gives `Negative KALIGN` exact `"cat vs dog"` / `"color vs model"` hard negatives to orthogonalize `G_rls` keys with **zero** `"but Y"` objective conflict.
- **GPU 1 (`v22b` — Two-Channel `"Not X, but Y"` Near-Miss)**:
  - `NEARMISS_P = 0.3` + **separate rank-64 `near_vec = out_norm(near_B(near_A(h_read)))` gated by `sigmoid(near_logit + 2.0 * c3)`** (`nested_memory.py:738–739`, **never** raw `hit`, so `near_vec` carries `Y` in an orthogonal subspace when `p_found → 0` while `c3 ≈ 0` unrelated misses inject `~0`).
