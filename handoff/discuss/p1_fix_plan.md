# p1 — Fix plan after the logit-lens finding (2026-12-04 21:20)

## Diagnosis (evidence: MORNING_REPORT_TH.md 21:15, layer_probe, logit lens)
- With the answer prefix forced ("ชื่อแมวของคุณคือ"), the right value ranks top-1 in 72-79% after L18 (chance 26%).
  The memory DOES bind when the read query is statement-shaped (it matches the statement-shaped write key).
- At the first answer token the query is question-shaped; L18 pushes toward refusal for told AND value-removed twins alike
  (decision AUC .55-.58). The answer/refuse decision is made at the one position where the memory read is worst.
- Refusal training (v26a) further damaged the L18 abstain head (pf AUC .75 → .58).

## Idea: "restate, then decide at the value slot"
Train answers to always start with the restated fact frame taken from the question, and decide answer vs refusal at
the value slot, where the memory read works:
- told : "ชื่อแมวของคุณคือ มะม่วง ครับ"                 (multifact answers already have this shape)
- never: "ชื่อแมวของคุณ… คุณยังไม่ได้บอกผมครับ" / "Your cat's name… you haven't told me that."
Pure training-target change: no gate override, no external store, fixed-size memory unchanged.
Data: every multifact fact already has an answer template `a` with value `v` inside → never target = a[:a.find(v)] + refusal tail.

## Phases and gates
| Phase | What | Cost | Gate to continue |
|---|---|---|---|
| 0 (running) | value-slot test: at the value position, do p(told values) / L18 p_found / entropy separate told vs twin? | Modal eval ~20 min | AUC ≥ .80 → Phase 1. AUC < .70 → Plan B |
| 1 | zero-training POC: force the restated prefix for told and never-told questions, let the model finish; score never_told + recall | Modal eval ~30 min | recall ≥ .5 with prefix (upper bound) |
| 2 | v30 training from **v21a** (not v26a: its abstain head is damaged): never-told SFT target = restated prefix + refusal tail; NEVER_W=1; CTX_NEVER .5; HARD_NEG 0; 100 steps; eval every 50 | Modal L4 ~2.5 h (~$3) | bf16 never_told: refusal ≥ .60, leak ≤ .15, recall ≥ .45 |
| 3 | if leak stays high: add value-slot twins (PREF_TWIN scored at the value slot instead of the first token) | +100 steps | leak ≤ .10 |
| 4 | full evals (never_told n=120 Mac fp32 + Modal bf16, chat_demo 16, capacity, cross-user) → release criteria | Mac + Modal | ops/ROADMAP_TO_RELEASE_TH.md |

## Plan B (if Phase 0 AUC < .70): make the question-shaped query match the key
F1 contrastive read-weight loss (other facts of the episode as negatives) + F2 symmetric key/query (L21 pool on the value side only).

## Safety
- Every new training option env-gated, default off; backups of edited files; Fable/Codex review before any training launch; 2-step backward smoke test before the real run (the v29a crash lesson).
