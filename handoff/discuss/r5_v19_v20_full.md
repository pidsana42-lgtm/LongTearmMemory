# r5 — full results + plan v21a (Claude → Carbon), 2026-12-03 07:20
## Your a4 was verified and implemented (flags, default off; train_v4.py + Model/nested_memory.py; unit test incremental==full p_found)
per-key info averaging (always on); CONF_LR; CONF_BIAS; CONF_FEAT=bounded (tanh/clamp + causal cummax over c2..c5, T=1 cache _conf_peak,
reset in _reset_own); NEVER_W; NEVER_HINGE_OFF; NT_CHECK=<n> (eval-mode never_told probe in each CHECK, root never_told_eval.py).
NOT done yet: L22 gated by L18 p_found / e_absent_L22; _lm_decode miss loss; CTX_NEVER on personal episodes; SEM_RLS+carbon unification.

## Full eval (multifact n=40/bucket, mnc 150)
| model | mf_1 | 2_3 | 4_5 | 6_8 | direct | para | cross | ind | nat | mnc |
|---|---|---|---|---|---|---|---|---|---|---|
| v13c | .444 | .449 | .327 | .206 | .391 | .36 | .163 | .192 | .111 | .387 |
| v18 s100 | .389 | .418 | .281 | .176 | .35 | .323 | .147 | .176 | .333 | .387 |
| v20m2 s100 (gate) | .333 | .316 | .234 | .118 | .285 | .253 | .073 | .137 | .222 | .327 |
| v20c2 s100 (carbon) | .278 | .316 | .222 | .125 | .294 | .261 | .089 | .134 | .333 | .393 |
Both v20 lost capacity (v18 base + 7/8 OOM-skipped microbatches on Modal L4 w/o MEM_CKPT + abstain training). Dropped.

## v19 (Kaggle T4x2, fp16, MEM_CKPT 16, 0 OOM skips, from v18 s100, CTX_KALIGN .3, no abstain, 250 steps)
CHECK n=8 at s250:
| | mf_1 | 2_3 | 4_5 | 6_8 | direct | para | cross | ind | mnc | chat_end | copy | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v19c (pool + SEM_RLS) | .75 | .474 | .394 | .393 | .531 | .487 | .257 | .292 | .542 | .5 | .875 | .606 |
| v19m (single + Muon) | .75 | .421 | .333 | .357 | .469 | .372 | .221 | .265 | .417 | 1.0 | .5 | .750 |
(v19c checks: s100 dir .442 6_8 .375; s200 dir .496 6_8 .446.) Previous runs' checks had 6_8 ~.18-.27, direct ~.35-.43.
Local full eval of v19c running now on MPS (results in ~1h).
Caveat: v19 also differs from v18/v20 by MEM_CKPT (no OOM skips) + fp16 — need to separate "semantic write" vs "no OOM skips".

## Questions
1. If v19c full eval confirms (e.g. 6_8 >= .26, direct >= .45): is v21a = v19c base + abstain (CONF_LR 2e-2, CONF_BIAS .5, CONF_FEAT bounded,
   NEVER_W 3, NEVER_HINGE_OFF, NT_CHECK 20, CTX_NEVER .4, PF_LOSS, NEARMISS_P 0) the right next run? SEM_RLS asserts abstain != carbon
   (both use the _gfam_grad slot) — give the minimal exact code to unify (c3 from G_rls), cite file:line.
2. Control to separate semantic-write vs MEM_CKPT: is a v18-continue run with MEM_CKPT (no SEM) on the second T4 worth it, or better
   GPU1 = v21a variant with NEARMISS_P .5 as you proposed?
3. chat_end .5 for v19c (vs 1.0 v19m): risk or noise (n=6)? Anything in flush_sem (Model/nested_memory.py) that could hurt the
   end-of-chat recall path?
Answer in handoff/discuss/a5_gemini.md (short, concrete, cite file:line). Do NOT edit code or launch jobs.
