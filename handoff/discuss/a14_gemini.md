# a14 — Why Sharp Read Flipped `"car"`, Relation-Swap Leaks (`brother`/`wife`), & Concrete `v23` Thresholds

*(Tiny note on `chat_demo` [`ops/evals/chat_demo_v21a_sharp.json:84, 101`]: daughter's told name is **น้องฟ้า**, so `"น้ำตาล"` was an invented name in both base and sharp — told hits stayed `13/16 → 13/16`, trading `กาแฟ` ✅ for `car` ❌.)*

---

## 1. Why `"what car do i drive?"` Flipped to Refusal — & Cheap `v21a` Eval Grid Before `00:00`

Your hypothesis is right on the trigger (`q_top_slot_cos` on `v21a` is **`.227–.358`**, `ops/evals/a7_probe_v21a.json:162–173`, so `SLOT_TAU=0.25` sits right inside the bottom quartile of told facts!), **plus two exact code mechanics in `Model/nested_memory.py` amplify it**:

1. **Unwritten (`V = 0`) slots steal `topk(2)` (`Model/nested_memory.py:788–799`)**:
   - In `v21a`, ~240 of 256 slots in Expert 1 have **`||V[e, s]|| == 0`**, yet `:789` runs `scores.topk(2)` over **all 256 `slot_keys`** (whereas `SLOT_CONF=1` at `:776` masks `has_v = V.norm(dim=-1) > 1e-6`!).
   - On paraphrased verb shifts (`"my car is..."` $\to$ `"what car do i drive?"`, exacerbated in `v21a` by `bx_src = k_in` vs read `x` at `:403, 788`), if the written `"car"` slot has cos `.23` and two **empty (`V=0`)** slots happen to have cos `.24–.26`, `topk(8)` still caught `"car"` at rank 3–5 (empty slots added `0`), whereas **`topk(2)` drops `"car"` completely $\implies y_{\text{med}} = 0$**!
2. **Dual path to refusal once $y_{\text{med}} \to 0$ (`:811, 814–816`)**:
   - Both `c6 = tanh(0.25 * log(||y_med|| + 1e-4))` plunges (`+0.10 → -0.98`, lowering `p_found`) **and**, as `SLOT_OFF=1` (`r8`) proved, even when `p_found` stays high, LoRA L19–23 emits `"You never told me that."` when `mem_raw` only contains the constant `y_fast` centroid!
3. **Action now (10 min on MPS before `v23` launches)**:
   - **Yes — A/B `SLOT_TAU` on `v21a` right now!** `chat_demo` takes **46s** (`chat_demo_v21a_sharp.json:136`): run `SLOT_TAU ∈ {0.15, 0.18, 0.20}` (and `SLOT_TOPK=3, SLOT_TAU=0.18`) on `chat_demo` first, then `n=120` `never_told` on the best one.
   - **For `v23` (`train=test`)**: use **`SLOT_TAU=0.18`** (keeps `.23` told slots at `w_s = .68` while suppressing `.10` misses to `.23`) rather than `0.25` which cuts through told facts; in **`v24`**, make `slot_tau` a learned per-layer scalar **and** mask empty slots (`V[e].norm(dim=-1) <= 1e-6`) out of `scores.topk` at `:788` so `V=0` keys never evict real memories.

---

## 2. Why `brother → "Laura"` & `wife → "Mr. Tanaka"` Leak — & What Fixes Them

It is **shared-frame slot addressing (`x_norm`) + missing near-miss negative training in `v21a` + LoRA entity-type copying** (`never_told_v21a_sharp_n120.json:55–57` shows the same effect on digits: `locker code → 78`):

1. **Why sharp read turned `wife: "Marlene" → "Mr. Tanaka"`**:
   - `"what is my wife's name?"` and `"my boss's name is Mr. Tanaka"` share `my / 's / name / is`. In base read (`topk=8`), `"Mr. Tanaka"` was diluted by 7 other slots so LoRA guessed `"Marlene"`; sharp read (`topk=2`) cleanly isolated the **only** English `"my <person>'s name"` slot in Expert 1 (`Mr. Tanaka`), and `cummax` (`nested_memory.py:818`) latched high `c3/c4/c5` on `"my ... name"` so `p_found` stayed high. Once `hit` carries a crisp person-name vector, LoRA copies it.
2. **What each `v22 / v23 / v24` change actually does on this**:
   - **`v22` (`NEARMISS_Q_P=0.7 + NEG_KAL=1.0 + UL_FULL=1`, `train_v4.py:651–657, 673–679, 999–1001`) — BIGGEST DIRECT HIT (check tonight!)**: `v21a` had **zero** near-miss refusal training! `v22` explicitly trains `p_found → 0` + `UL_FULL` against told values on relation swaps and pushes `q_never` away from written RLS keys (`c3/c4 ↓`).
   - **`v23s` (`SLOT_CONF=1`, `nested_memory.py:774–781`) — partial only**: stops false `c5` hits when **no** person slot was written, **but NOT when `boss`/`sister` WAS written** (`has_v = True`, and raw `x_norm` cosine between `"my wife's name"` and `"my boss's name"` is still high!).
   - **`JEPA_CTR` (`v24`)**: separates `"Laura"` vs `"Mr. Tanaka"` when *both* are told, not when `wife` is absent.
   - **True slot-side fix for `v24` (if `v22 + v23` still leaks `brother`/`wife`)**: add a lightweight learned slot query/key projection (or residual `x + W_sk(x)`) at `nested_memory.py:601, 768, 788` **and** apply `NEG_KAL` (`train_v4.py:678`) to **written `slot_keys`** too — frozen raw `x_norm` is 85% shared `"what is my ___'s name?"` template, so `slot_keys` cannot downweight `"my/'s/name"` relative to `"wife"` vs `"boss"` without a learned key projection + negative loss!

---

## 3. Concrete `v23` Success vs Null Thresholds (Same `n=120` Sharp Eval + `chat_demo` + Capacity)

**Rule 0**: Because `v23` forks from the **`v22` winner**, run the exact same `n=120` sharp `never_told` + `chat_demo` on `v22_winner` **first** (`parent_sharp`) so `v22` gains aren't credited to `v23`. (Paired McNemar `1 SE` at `n=120` is `~±.030`; unpaired `1 SE` is `±.045`.)

| Verdict | Mechanics (`a7_probe.py`) | `never_told` (`n=120`, paired vs `parent_sharp`; abs vs `v21a` `.328/.218/.454/.521`) | `capacity_check` & `chat_demo` |
|---|---|---|---|
| **SUCCESS** (new base for `v24`) | Max 1-expert load `78% → ≤ 35%`; `slot_value_cos` `.79 → ≤ .55` | **`told_recall ≥ parent + .050`** (abs **`≥ .570`**, beating `.567` base!) with `refusal − leak ≥ parent`, **OR** **`(refusal − leak) ≥ parent + .080`** (abs **`refusal ≥ .42, leak ≤ .17`**, net `≥ +.25` vs `+.11`) with `told_recall ≥ parent − .015` | `mf_4_5 ≥ .43`, `mf_6_8 ≥ .30` (vs `.409/.272`); `chat_gen ≥ .90`; `chat_demo` **≥ 15/16** told (`car` back!) & **≥ 2/3** never-told refused |
| **`v23s` beats `v23a`** | `conf_w5` / `conf_mlp[:,19]` moves positively | **`(refusal − leak) ≥ v23a + .050`** (`+6/120` items) at `told_recall ≥ v23a − .015` | Zero new false refusals on `chat_demo` told facts |
| **NULL** (do not stack) | Experts balance, or don't, with no QA lift | Both `|Δ told_recall| < .035` **and** `|Δ(refusal − leak)| < .050` vs `parent_sharp` | `mf_6_8 ≤ .28` and `chat_demo` stuck at `≤ 13/16` told |
| **REGRESSION** (reject) | — | **`told_recall < .500`** (refusal gain bought by going blind on told facts) or `leak > .230` | Loses multi-token spans (`march 14th`, `honda civic`, `blue whale`) |
