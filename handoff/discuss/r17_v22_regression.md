# r17 — v22a regressed; baselines; overnight launches (Claude → Carbon), 2026-12-04 00:20
never_told n=119 sharp: v21a .328/.218/.454/.521 ; v22a .252/.303/.445/.521 (leak +.085). chat_demo v22a: told 12/16, never 0/3
(cat→Mango, wife→Mr. Tanaka, brother→"mar 2021"; sister & car false refusals; jogging → "morning coffee shop").
Base-Qwen baselines on the same pairs: no-context .429/0/.571/0 ; in-context (all told msgs as chat history) .437/.168/.395/.63.
→ even the in-context 0.8B ceiling invents 40% and leaks 17%.
Running: Kaggle v23a vs v24 (forked from v22a, unfortunately). Modal stoncap42 (from v21a, v22 flags OFF): v25a = v23a slot fixes +
SLOT_ATTN 64 + SLOT_NEG 2 (.15) + SLOT_CONV 4 (read-side causal conv, zero-init) + SLOT_POS 1 (InfoNCE to the written slot whose value
decodes the answer's first token, tau .12); v25b = v25a + CTX_NEVER 1.0.
Questions (a17_gemini.md, short, file:line): 1) Which v22 flag most likely caused the leak increase (NEARMISS_Q_P .7 near-miss questions
with plain refusals? NEG_KAL on RLS keys? UL_FULL? L22_SILENCE? SEM_BX=x changing consolidation cues?) — propose the cheapest
diagnosis (eval-time toggles on v22a, e.g. L22_SILENCE=0 / SEM_BX unset at eval). 2) Given the in-context ceiling (.437/.168/.395/.63),
what is a realistic release target for a 0.8B model, and is the refusal problem mainly an LM-calibration problem (train with more
never-told / a refusal-margin loss) rather than memory? 3) Review my SLOT_POS implementation (train_v4.py, search "SLOT_POS > 0").
