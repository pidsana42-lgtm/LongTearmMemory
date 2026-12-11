# m10 — Related-work meeting (Claude + Gemini Carbon), 2026-12-03 19:45

Inputs: handoff/discuss/a10_gemini.md (Carbon, web-verified list) + Claude's independent search (Titan-Llama 2610.19210,
Prometheus Mind 2601.15324, Larimar 2403.11901, MesaNet 2506.05233, MemoryLLM/M+, LM2 2502.06049, ARMT 2407.04841, EM-LLM 2407.09450,
STALE 2605.06527, MemConflict 2605.20926). Claude spot-checked Titan-Llama abstract: post-training retrofit of fixed-size neural memory
into Llama-3.2-1B for long-document QA (single document, no cross-session persistence, no abstention) — closest in mechanism, not in goal.

## Verified tonight (Claude, against code / data)
- Zero-retrain v21a never_told n=60: base .167/.367/.467/.567; SLOT_LS .367/.25/.383/.417; **sharp read all layers .317/.233/.45/.55 (best)**.
- PersonaMem-v2 v21a n=140: mem .243 = nomem .25 (chance). Carbon's causes CONFIRMED in code: read gate trained shut on general/advice
  prompts (train_v4.py:940 with prompts at :876); our eval calls end_session once after ~2k tokens (buffer 64) and drops assistant turns.
- Lightning: SSH works but uploads drop at ~80–100MB; stopped per user. v23b not launched.

## Agreed plan
1. v23 (Kaggle after v22, ~00:00): v23a (sharp read train=test + ROUTER_BAL + SLOTK_ORTHO + YMED_READ) vs v23b (+SLOT_LS), both from v22 winner.
2. v24 candidates (Carbon top-3, pending v23 results):
   a. pattern-separated LS consolidation: dedupe buffer (cos<.8, N<=active slots), ep_s by effective step, sparse ReLU²/entmax slot read,
      NEG_KAL on routed slot_keys;
   b. p_found fed by slot features (routed top-1 slot cos, top1−top2 margin, ||y_med||) + centered y_fast; 2-score "not X but Y";
   c. PersonaMem: stop closing read gate on advice prompts; (sleep-time latent persona slots = later, larger change).
3. Fix personamem_eval: end_session per snippet, keep assistant turns as context.
