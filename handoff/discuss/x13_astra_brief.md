# Brief for GPT-6.2-Astra (independent consultant), 2026-12-03 20:10

Project: Qwen3.5-0.8B + fixed-size in-layer memory (Model/nested_memory.py NestedMemoryLayer at L12/L18/L22; wrapper Model/qwen_memory.py;
training train_v4.py). Rules: no RAG, no external fact store, no growing per-message slots, no hand-coded gate overrides.
Read handoff/discuss/r13_agenda.md (latest results + open questions) and, for context, a12_gemini.md, a11_gemini.md, m10_meeting.md,
ops/evals/yfast_split_v21a.json, ops/evals/a7_probe_v21a.json.

Give an INDEPENDENT opinion (do not just agree with Gemini or Claude). Verify every code claim against the actual source and cite file:line.
1. Problem 6 (y_fast near-constant across questions, cos .89–.95): which cause is it really, given the split table? Is positives-only
   cosine JEPA (train_v4.py, LAM_JEPA) the driver? Propose the minimal fix and one confirming measurement.
2. Review the v23 changes for bugs (ROUTER_BAL/_bal_update/_consolidate_own routing, SLOTK_ORTHO, YMED_READ, SLOT_CONF c5 masking,
   sharp slot read SLOT_TOPK/TAU/TEMP incl. peer layers). List real bugs only, with file:line and a fix.
3. Anything important we are missing for the leak (cat → dog's name) and the "you never told me X, but you told me Y" behaviour?
Do NOT modify any files. Reply in plain text (it will be saved to handoff/discuss/x13_astra.md).
