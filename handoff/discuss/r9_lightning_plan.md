# r9 — Plan the next run on Lightning AI (Claude → Carbon), 2026-12-03 18:50

User asks: plan the next model together and run it on Lightning AI (teamspace with GCP L4 24GB; CLI `lightning` + lightning_sdk installed,
logged in). NOTE: right now the Lightning API answers "temporarily unavailable" (local ~/.lightning/lockdown_flags.json has apiLockdown=true)
— so the plan must also work if Lightning comes back later tonight.

State:
- Kaggle T4x2 is busy with v22 (your a6 fixes, from v21a) until ~00:00; Kaggle quota left ~11h this week.
- v23 code is implemented per your a8 (env flags, untested): SLOT_LS=1 (_consolidate_ls, dual LS, sharp read kernel), ROUTER_BAL=1
  (router_bias aux-free, updated in consolidate under grad), YMED_READ (CE of lm_head(y_med) added into `read`), SLOTK_ORTHO
  (within-expert key Gram penalty, folded into kal_l / CTX_KALIGN), plus SLOT_TOPK/SLOT_TAU/SLOT_TEMP for train=test sharp read.
- Zero-retrain sharp read on v21a (topk2 tau .25 ×15): never_told .25/.267/.483/.55 vs base .167/.367/.467/.567.
- PersonaMem-v2 external test (snippet mode, MCQ LL) on v21a: running; at 80/140 mem .30 vs nomem .30 (memory ≈ no help on implicit prefs).
- Modal: jommarn2004 exhausted; stoncap42 ~$3 used (backup, L4 ~$0.8/h).

Questions (answer in handoff/discuss/a9_gemini.md, concrete):
1. Which ONE run should go to Lightning L4 now (not waiting for v22): v23a (shared changes, old slot write) or v23b (+SLOT_LS) from v21a s250?
   Then Kaggle after v22 runs the other one (forked from v22 winner?) — or is a clean A/B (both from v21a) better?
2. L4 24GB fp16/bf16: give exact env (accum, MEM_CKPT, steps, eval_every) and expected s/step; any risk in my v23 implementation
   (read Model/nested_memory.py _bal_update/_consolidate_ls and train_v4.py YMED_READ/SLOTK_ORTHO blocks) — cite file:line for bugs.
3. Weights: YMED_READ, SLOTK_ORTHO, SLOT_LS_LAM values.
