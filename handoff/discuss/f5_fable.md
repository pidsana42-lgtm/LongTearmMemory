# f5 — review of v30e and the cummax check (Fable)

**Verdict: no bug. Keep v30e running.** One optional change is in (c).

## 1. The cummax check
**The probe is valid.**
- `_conf_peak` only enters when `T == 1` (nested_memory.py:872), and pf_slot.py does a single full-sequence forward. Nothing needs clearing.
- `ids = prompt + frame` with `vpos = len(ids)-1` (pf_slot.py:56-57) is the last frame token, whose output predicts the first value token. That is the right index; the f3 off-by-one is gone.
- The model is in `eval()`, so `conf_x` dropout is off.
- One cosmetic point: the second return value at l.32 (`pf[0, 0]`) is unused.

**It does change the diagnosis, but toward v30e, not against it.**
- .99 against .99 is a *trained* readout. v21a's PF loss pushed told→1 at p0 *and at the value position* (train_v4.py:705-708), and pushed never→0 only at p0..p0+4.
- So the head learned "inside an answer frame ⇒ found". `conf_x(x)` sees frame-ness, and c2-c5 are irrelevant once the bias plus `conf_x` dominate the logit (≈+4.6). Toggling cummax cannot move a saturated sigmoid.
- What the probe does not tell us is whether the **features** separate. Run this next (zero training, 10 min): from the same forward, dump c1-c6 at vpos and report the per-feature AUC plus a 5-fold logistic-regression AUC on [c1..c6].
  - **If that is ≤ .6:** no L18 head can separate told from twin, whatever its training. The signal that *does* separate is downstream: p(told values) at the vslot gives AUC .75-.78 at L23 (P0). In that case the decision must be learned **after** L18, by LoRA L19-23 (which is what v30e enables) or by an abstain head at L22 that reads the post-L18 residual (v30d).
  - **If it is ≥ .7:** add a feature computed *from the read* rather than from the query match. Candidates are the concentration of the ridge coefficients over writes (entropy of `k_jᵀ(G+λI)⁻¹q`) or `cos(y_fast, nearest written value)`.

## 2. v30e code (diff against ops/train_v4.py.bak_v30e)
**(a) Off-by-one: correct.**
- `ce_dec = CE(logits[vslot], ids[vslot+1])` (train_v4.py:581).
- `ce_tail = CE(logits[vslot+1:-1], ids[vslot+2:])` (l.582). Lengths match (T−vslot−2), and the guard `vslot+2 < T` keeps it non-empty.
- `encode_qa` ends at `<|im_end|>` with no unlabeled trailing tokens (train.py:42-45), so nothing extra is trained.

**(b) Two sequential rebuilds: safe.**
- The second rebuild does exactly what the first did relative to the main items' graphs, which v30a already survived for 50+ steps.
- It clears only Python attributes (`_grad_state`, `_gfam_grad`, …, l.1163-1165) and creates new tensors. `G_rls` is cloned at nested_memory.py:310/432.
- `_commit_state` does not touch the buffers under grad, and `_bal_update` only edits `router_bias`, which never enters a graph (l.561-566, l.805).
- Twin 1's loss graph holds only *detached* state plus params, so twin 2 cannot clobber it.
- Cost: one extra rebuild and its QA forward stay alive until backward. Watch the log for `OOM skip episode` (l.1588). A silent skip removes exactly the long, multi-fact episodes you need.

**(c) Routing pf/UL on twins: change UL, keep BCE.**
- **p_found BCE → routed:** fine, because it is a head-only target.
  - Risk: with non-separating features, the head will settle near the base rate. pf_told already fell .87 → .69 in v30a, so told answers get about .3·e_absent at the value slot, which costs recall.
  - If the feature probe in §1 comes back ≤ .6, set the vslot BCE weight to about .1, or drop it on twins.
- **Unlikelihood (other told values at the vslot, twin memory) → all params.** It is a minimal-pair decision signal, the same kind as the twin CE, and it is the direct anti-leak lever for LoRA.
  - Today it lands in `pf_l` and is routed (l.788-790). This is the one flag I would change before relaunching: add the UL to `lm_term` when `route_all`.

**(d) Other risks.**
- **Balance at the decision token.** Told CE is the mean over the whole answer, so the vslot is about 1/12 per item, times roughly 4-8 items. The twin CE is about 1/10 per item, times 2. That gives about 3:1 answer:refuse at the decision token. Fine; do not lower TWIN_N.
- **The twin's question is also asked under told memory in the same step** (it is drawn from `ep["qa"]`), so the pair really is minimal. Good.
- **The paraphrase or cross-lingual told forms (p .6) give no twins** when the answer lacks the literal value. Twin coverage is therefore biased toward direct forms, while the eval mixes forms. Report `TWIN_STATS` built/skipped at s50.
- **Logging:** `info["twin_sft"]` and `pf_twin` keep only the last twin (l.1305-1308). Average them.
- **The in-training CHECK cannot judge v30e.** Its never-told questions are canned and n=20. Gate on twin_gen min(gen_told, gen_twin) at s50: kill < .35, continue ≥ .45.

**(e) Still the right run?** Yes. Saturation makes v30e *more* justified: the only place a told-vs-twin signal exists (L19-23) is now trained by minimal pairs. Relaunch only for the UL change in (c); otherwise let it run and do the feature probe in parallel on CPU or Mac.
