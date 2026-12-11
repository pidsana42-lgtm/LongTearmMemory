# a12 — Root Cause of Constant `y_fast` (`.89–.95` Across All 3 Layers), Diagnostic Split, & Exact `FAST_CENTER` Code

---

## 1. Root Cause: Why ALL Three Layers (`L18` RLS and `L12/L22` Muon) Have `.89–.95` Cosine

It is **both `(a)+(c)` (write/query DC amplified 7× by ridge regularization) AND `(d)` (anisotropic `LAM_JEPA` targets actively training `y_fast[p0]` to a constant centroid)**:

1. **7× Ridge Signal-to-Mean Attenuation in `SEM_RLS` (`Model/nested_memory.py:294–299, 409–414`)**:
   - Across an episode of $N \approx 80$ tokens, `v_t = v̄ + δv_t` and `k_t = k̄ + δk_t` accumulate $W_{\text{tot}} \approx 15\text{–}30$ along $(\bar{k}, \bar{v})$, whereas a single fact $(\delta k_i, \delta v_i)$ has weight $w_i \approx 0.15$.
   - Through $(G + \lambda I)^{-1}$ (`rls_lam = 1.0` at `:249`): the episode mean passes at **$\frac{15}{15 + 1} = \mathbf{94\%}$ gain**, while each specific fact passes at **$\frac{0.15}{0.15 + 1} = \mathbf{13\%}$ gain** (`52:1` energy ratio in favor of `fast_out(v̄)`!).
2. **Template-Suffix Query Collapse at `p0` + Uncentered Poly Kernel (`ops/evals/yfast_probe.py:19, 35`, `Model/nested_memory.py:260–262`)**:
   - Every prompt in `yfast_probe.py:35` ends with the **exact same 9 chat-template tokens** (`<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`), so `q[0, -1]` shares ~90% template DC $\bar{q}_{\text{tmpl}}$ even on `"เมืองหลวงของฝรั่งเศส"`.
   - Plus `outer = p * p^T` (`:261`, `||p||=1`) has $\operatorname{tr}(p p^\top) = 1$, forcing a strictly positive diagonal DC `I / poly_dim` on every key and query.
3. **Smoking Gun Explaining Why `L12` (`.911`) & `L22` (`.912`) Match `L18` (`.918`) — Anisotropic `LAM_JEPA` (`train_v4.py:462–474, 686–696`)**:
   - `LAM_JEPA = 0.5` minimizes `1 - cos(y_fast[0, p0], _value_targets(val))` on **all 3 layers** (`:690–692`), with **positives only and zero negatives**.
   - `_value_targets` (`:465–473`) feeds `" " + val` (position `0..1`, no context) into frozen Qwen, where Transformer rogue dimensions give unrelated values pairwise cosine **`~0.85+`**. When `q_p0` barely varies, the loss-minimizing shortcut for all 3 layers is to output Qwen's constant L13/L19/L23 centroid $\bar{t}$!

### One 8-Line Measurement to Split All Four Causes (`ops/evals/yfast_probe.py`, 15s MPS)
Log these 4 cosines on 1 episode of `v21a`:
1. **`cos(yf, fast_out(v_bar))`** (where `v_bar` is the `w_t`-weighted mean of written `v` in `flush_sem:397`) $\to$ measures **`(a)` value-mean dominance** (expect `> .90`).
2. **`cos_offdiag(q_p0)` vs `cos_offdiag(q_content_mean)`** (`q[0, -1]` vs `q[0, 3:-9].mean(0)`) $\to$ measures **`(b)` template-token `p0` collapse**.
3. **`cos_offdiag(k_written)`** (`k` at `:396` for `w_t > 0.05`) $\to$ measures **`(c)` key + `p p^T` DC**.
4. **`cos_offdiag([_value_targets(w, f["value"])[0] for f in sc["facts"]])`** $\to$ measures **`(d)` JEPA target anisotropy**.

---

## 2. Minimal In-Layer, Fixed-Size, Checkpoint-Compatible Fix (`FAST_CENTER=1`)

**Why `(a)` alone is NOT enough**: Even if $\sum w_t \tilde{v}_t = 0$, when `q_i` at `p0` is `92%` shared template vector $\bar{q}_{\text{tmpl}}$, $M_{\text{eff}} \bar{q}_{\text{tmpl}} \neq 0$ still adds the same constant vector to every question! Combining **message value centering `(a)` + learned null-query subtraction `(b)` + trace-free poly `(c)` + episode-contrastive JEPA `(d)`** fixes all 3 layers in **~22 lines**, uses **only 1,025 new floats/layer (zero episode buffers, identical `T>1` and `T=1` behavior!)**, and starts smooth from `v22/v23` via `fc_logit`:

### A. `Model/nested_memory.py` (`FAST_CENTER=1`)
```python
# 1) __init__ (~line 251): 1 learned null-query input + smooth ramp gate (starts at sigmoid(-2.0)=0.12 -> ckpt-safe!)
self.fast_center = os.environ.get("FAST_CENTER", "0") == "1"
if self.fast_center:
    self.x_null = nn.Parameter(torch.zeros(d_model, dtype=torch.float32))
    self.fc_logit = nn.Parameter(torch.tensor(-2.0))   # put fc_logit in CONF_LR (2e-2), x_null in 2e-3 group

# 2) _feat (:260-262): remove guaranteed positive trace DC (I / poly_dim) from degree-2 outer product
p = F.normalize((self.Wq2 if query else self.Wk2)(x), dim=-1)
outer = p.unsqueeze(-1) * p.unsqueeze(-2)
if getattr(self, "fast_center", False):
    outer = outer - torch.sigmoid(self.fc_logit) * (torch.eye(self.poly_dim, device=x.device, dtype=outer.dtype) / self.poly_dim)
f = F.normalize(torch.cat([F.normalize(base, dim=-1), outer.flatten(-2)], dim=-1), dim=-1)

# 3) flush_sem (:409-413, RLS) & forward (:684/:730, Muon): subtract w_t-weighted message mean from v before writing
if getattr(self, "fast_center", False):
    wt_ = (theta / max(self.max_lr, 1e-8))             # (B, Tw, 1)
    v_bar = (wt_ * v).sum(dim=1, keepdim=True) / wt_.sum(dim=1, keepdim=True).clamp(min=1e-6)
    v = v - torch.sigmoid(self.fc_logit) * v_bar       # kills 80x DC amplification in (G + lam I)^-1 !

# 4) forward read (:640-641): subtract learned null-query response (cancels template DC q_bar at both T>1 and T=1!)
h_read = self._mem_read(M, q)
if getattr(self, "fast_center", False):
    q_null = self._feat(self.in_norm(self.x_null.view(1, 1, -1)), query=True).expand(B, 1, -1)
    h_null = self._mem_read(M, q_null)                 # (B, 1, d_mem), zero episode state needed!
    h_read = h_read - torch.sigmoid(self.fc_logit) * h_null
y_fast = self.fast_out(h_read)
```

### B. `train_v4.py` (`:686–696`, Episode-Contrastive Centered JEPA — Zero Extra Forwards)
Pass the episode's `vals` list (already built at `train_v4.py:966`!) into `qa_loss_multi` (`told_vals=vals` on told items too); when `FAST_CENTER=1` and `len(vals) >= 2`, center `_value_targets` across the episode's facts and apply InfoNCE (`tau=0.15`) at `p0` so `y_fast[0, p0]` is explicitly pushed toward `val` and **away** from the other `K-1` told values in the same episode!

---

## 3. Timing: Wait for `v24` — Do NOT Put `FAST_CENTER` Into Tonight's `v23`

**Keep tonight's `v23` (~00:00) strictly as agreed in `a11` (`GPU0 = v23a`, `GPU1 = v23s [SLOT_CONF=1]`), and run `FAST_CENTER=1` in `v24`:**
1. **No confounding**: `v23` isolates uncollapsing the 2,048 slots + aligning `p_found` with written slots.
2. **LoRA origin shift (`r8` `SLOT_OFF` lesson)**: In `v21a`/`v22`, LoRA L19–23 uses `ȳ_fast` (`||y_fast||≈30`) as its geometric reference frame; subtracting `ȳ_fast` rotates `hit = out_norm(y_fast + y_med)` and shifts `c1/c2` scales, needing its own dedicated run (`fc_logit` ramping `-2.0 → +2.0`) rather than risking `v23`'s clean slot A/B on your remaining ~11h Kaggle quota.
3. Run the 8-line MPS probe above tonight for `$0` while `v23` trains on Kaggle so `v24` launches with verified numbers tomorrow.
