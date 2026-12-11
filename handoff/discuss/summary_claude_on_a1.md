# Claude's assessment of a1_gemini.md (2026-12-02 20:25)
Verified in code:
- A (out_norm erases read magnitude; gate_read sees only x): CONFIRMED nested_memory.py:387,519-527. Strong explanation for refusal 0-5% and confident wrong answers.
- B (write gate BCE target 1 on every user token incl. filler/distractor sessions): CONFIRMED train_v4.py:228-229 (was my design). Plausibly floods M.
- C (multi-token values split by shift_key token chain; near-miss answers): consistent with chat_demo (december 14th, blue Honda Civic).
Overstated: ridge_v13b zero-train gain (.406->.443, .266->.299) is within noise (~±.05); I don't count it as proof.
Literature IDs not independently verified yet (MesaNet 2506.05233, ATLAS 2505.23735, LaCT 2505.23884, Gated Attention 2505.06708, EM-LLM 2407.09450, Nested Learning 2512.24695, Trellis 2512.23852, Lattice 2504.05646).
Plan: build on v18 (KALIGN works: s200 mf .474/.333/.286).
 1) v20 first (smaller, clean metric): pre-norm confidence -> p_found + learned e_absent; familiarity f_ridge from G_fam; hard-negative CTX_NEVER; drop BCE(gw,1) on user tokens -> sparsity hinge. Keep KALIGN.
 2) v19_sem_rls later (big change: RLS memory + L22->L18 span adapter, deferred write) — stage it after v20.
