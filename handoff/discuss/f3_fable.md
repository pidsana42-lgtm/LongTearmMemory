# f3 — review of p2 (restate-then-decide + gradient routing) (Fable)

## 0. Two corrections first
- **The L12/L22 abstain heads do not exist.** `MEM_ABSTAIN` is popped before the extra layers are built (Model/qwen_memory.py:122, unless `MEM_ABSTAIN_ALL=1`), so `_pf_now` is never set on L12/L22. The probe's 0.0 is a None turned into a number. So "abstain heads of each memory layer" in p2 means **L18 only**. This also corrects my f1 claim: PF_FORCE forced only L18.
- **P0 has an off-by-one, and it inflates the result.** In logit_lens.py the value-slot `pf_vpos` reads `_pf_now[0, -1]`. That is the last position of `p + full_g[:k] + [gold_ft]`, i.e. the position whose **input is the gold token**, not `vpos = len(p)+k-1`. Under told memory the query contains the gold token, so familiarity matches it directly; the conf features are `cummax`ed as well. Use `pf[0, vpos, 0]`. p_gold, p_vals and entropy are taken at `vpos` and are fine.

## 1. Is the plan sound?
The idea is sound. Today the told and never targets both make the first token the decision point, and that is where the query is question-shaped. Using the same frame for both moves the decision to the value slot, where the read is statement-shaped. Go if P0 (fixed) passes.

**Capacity of the L18 abstain head alone.** The levers are `conf_x` (d→16), `conf_mlp` (21→1), `conf_w3/w5`, `e_absent` and `near_*`, so its only output is `(1-p_found)·out_norm(e_absent)·res_scale·g_read` (nested_memory.py:887-892).
- `out_norm` normalises e_absent, so training can only change its **direction**. Its size comes from res_scale and (1-p_found), up to about 68% of ‖h‖, so magnitude is not the issue.
- The real limit is that it is **one fixed direction for every position and language**. It must leave the frame tokens alone (p_found high there) and flip only the value slot to the tail. The first divergent tail token is the hard part; the frozen LM will continue "…คุณยังไม่ได้บอก" by itself.
- Ablating L18 already raises answering, so e_absent is already a refusal direction. v30a may work but is tight.

**Change v30b.** Instead of a free rank-4 adapter on L19-23, gate the adapter with L18's signal: `Δh_l = (1 − p_found_L18)·B_l A_l h_l`, zero-init B. Same pattern as L22_SILENCE (qwen_memory.py:173-180). The adapter can then only act where memory says "absent", so it cannot learn "refuse questions that look like X". A free adapter trained only on refusal CE learns exactly that from question style, which is the v26a failure.

**Never CE only from the value slot onward.** Set frame-token weight to **0** in L_ref (p2 has .3). L_ans on told items already teaches the frame. Routing the frame CE into the abstain head only lets it move p_found on frame tokens, which is noise.

**Is `autograd.grad` correct?** Yes, if done in this order:
- The CTX_NEVER pool items read the shared `saved` state (train_v4.py:1143-1147), so the L_ref graph shares the write graph and LoRA activations with L_ans.
- At train_v4.py:1434, call `g = torch.autograd.grad(L_ref/accum, ref_params, retain_graph=True, allow_unused=True)` **first**, then `(L_ans/accum).backward()`, then `p.grad = g_i if p.grad is None else p.grad + g_i`. Reversing the order without retain_graph fails.
- This is exact: no L_ref gradient reaches the write path or LoRA, which also removes the "make writes weaker to refuse" pressure.
- The extra cost is the activations held for the second pass. No separate forward is needed.
- Twin items with detached state are fine either way.

## 2. Implementation map
- **Never target, pool questions.** At train_v4.py:1135-1139, `f` is a multifact fact dict with `f["answer"]` and `f["value"]`. Build `i = f["answer"].find(f["value"])` and append `("__NEVER__", f["question"], f["answer"][:i] + tail)` only when `i > 0`; otherwise fall back to the canned refusal. The never branch already uses `item[2]` as the target (l.1151), and `item[3]` stays unset. Set `HARD_NEG=0` as planned.
- **Return the CE separately.** `qa_loss_multi` mixes CE with the general-prompt KL, gate, read and UL terms (l.732). Add a `route=True` flag that returns `(total − out_m.loss, {"_ce": out_m.loss})`, and have the CE use a label mask from the value slot onward.
  - In `run_multi`, put `l` into `tot` and `_ce` into `L_ref`. Return L_ref in info and drop it before the float aggregation at l.1436-1440.
  - Keep the never items' general KL and gate terms in L_ans. They are regularisers, not refusal.
- **Twin-never items.** They can't go into `items`: the restore loop at l.1142-1146 would overwrite their state with `saved`. After the item loop at l.1179, factor l.1077-1091 of `pref_twin_loss` into `_twin_state(w, ep, mems, v)` returning `(st2, sg2)` (rebuild in grad mode, then detach, exactly as now).
  - Do **not** rebuild under `no_grad`. That path `copy_`s into `M/S/G_rls` and touches `expert_strength` (the version-counter trap noted at nested_memory.py:393).
  - Set the states, then call `qa_loss_multi(w, q, a[:a.find(v)] + tail, never=True, route=True, lam_read=0)`.
- **PF_LOSS at the value slot** (train_v4.py:641-662).
  - Never items: replace the `p0..p0+4` window (l.651-654) with the position before the first tail token: `a0_ + len(tok(frame).input_ids) - 1`. Recompute it, because Thai tokenisation can merge across the boundary; reuse logit_lens's prefix-match loop.
  - Told items: keep `_vpos(val)` (l.658) and drop `p0`, or weight p0 at .1.
  - Move the UL "do not start with a told value" (l.664-670) from `p0` to the same value-slot position. At p0 it now prevents nothing.
  - pf comes from `pfs` (l.531), which is L18 only.

## 3. Init
**Use v21a.** Its pf AUC is .75 vs .58, and the LoRA in v26a learned canned refusals at the *first token*, which is exactly the habit this plan has to unlearn. Its LoRA was also trained *with* gradients flowing into LoRA, the opposite of routing. v26a is the wrong prior on both counts.

## 4. Single kill/continue metric at s50
**Decision AUC at the value slot, told vs value-removed twin**: log p(gold first token) − log p(first tail token), on the 90 twin pairs, teacher-forced up to the frame (the logit_lens decision row moved to `vpos`).
- **Continue** if it is ≥ .75 and rising. **Kill** if it is < .65.
- It is the number that has been stuck at .55-.60 through every arm so far. Rates can be moved by bias; AUC cannot.
- Sanity guard: told answer rate ≥ .4.

## 5. Possible misreadings
1. **The value lens has no twin or empty control.** `vrank` is computed only for `cond == "told"` (logit_lens.py:108). Given "ชื่อแมวของคุณคือ", the *type prior* already picks a name over a date or an amount, so uniform chance (.26) is the wrong baseline.
   - The jump at L18 may also be partly where the logit lens starts to read out (about 2/3 depth) plus a 68% residual injection.
   - Compute vrank for the twin and with `bypass_memory`. Report top-1 on **type-matched** pairs.
   - If the twin reaches about .6, "memory binds" is mostly the prior, and the value-slot decision will be weak too.
2. **The decision-lens drop from L17 to L18** crosses the layer where memory adds 68% of ‖h‖. It is not a like-for-like comparison. It shows e_absent plus a generic memory vector, which the ablation agrees with.
3. **Told p_found ≈ .8 still injects about .2·e_absent.** Part of the drop toward refusal on told items is the miss path's weight, not the model judging the fact absent.
4. **Readout top-1 of .30 at question end is only +7pp over chance.** This is consistent with the question-shaped query not addressing memory. Restate-then-decide relies on that; it does not fix it. Plan B (F1 alignment) remains the fallback if fixed-P0 < .70.
5. **Check `L22_SILENCE` in v21a's config.** If it was 1, L22's 13% is already scaled by L18 p_found, so a refusal routed through p_found also silences L22. That is fine, but the arms should be consistent.
6. **Classifier.** REFUSE_V2 must match the new tails exactly. Otherwise restated refusals get counted as "invented".
