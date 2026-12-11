# c1 — Codex task: PREF_TWIN (reference-free preference loss on twin episodes) in train_v4.py

## Context (read first)
- Repo: Qwen3.5-0.8B + in-layer NestedMemory (Model/nested_memory.py, Model/qwen_memory.py). Training: train_v4.py.
- Problem (diagnosed, see handoff/discuss/a19_related_work.md): refusal was taught by SFT (`CTX_NEVER`, `NEVER_W`, `HARD_NEG`
  in `run_multi`, train_v4.py ~1032-1100). The model now refuses 69% of questions whose facts WERE told, although memory holds the
  info. Literature (Cheng et al. 2024 Idk; Divide-Then-Align) says preference optimisation fixes SFT over-conservatism.
- Hard constraints: no RAG / external store, no hand-coded gate overrides. Do NOT touch tokens/credentials files
  (~/.cache/huggingface, ~/.modal.toml, any *token*). Do not run network commands.

## What to implement (env-gated, default OFF so old runs are bit-identical)
`PREF_TWIN` (float prob per multifact episode, default 0), `PREF_BETA` (default 2.0), `PREF_GAMMA` (margin, default 0.5),
`PREF_W` (loss weight, default 1.0).

For a multifact episode `ep` (has `ep["multifact"]`, `ep["qa"]` = list of (question, answer, value), and sessions/msgs):
1. **told twin**: with the normal consolidated memory state (same as existing told QA items), pick one told item (q, a, v).
   chosen = a (the gold answer), rejected = the refusal string used elsewhere for never-told items (reuse the existing
   refusal-target helper / text in train_v4.py; Thai vs English by question script, same as current code).
2. **never twin**: build a second episode from the same scenario with every message that contains `v` (case-insensitive)
   removed; skip the twin if no message remains or if `v` still appears anywhere. Consolidate memory for that reduced
   episode the same way `run_multi` does for the normal episode (reuse the code path, do not duplicate memory logic).
   Ask the SAME q. chosen = refusal string, rejected = an answer that leaks ANOTHER told value of this episode
   (format it like `a` with v replaced by that other value; if none, rejected = a).
3. Loss (SimPO-style, reference-free): for each pair, `s(y) = mean token log-prob of y given prompt+memory` (answer tokens
   only, same masking as qa_loss_multi). `L = -logsigmoid(PREF_BETA * (s(chosen) - s(rejected)) - PREF_GAMMA)`.
   Add `PREF_W * L` to the episode loss; log mean `pref_told_margin`, `pref_never_margin`, `pref_n` into the step info dict
   that is already printed every 25 steps.
4. Memory gradients must flow exactly as they do for normal QA items (the `_grad_state` / `_gfam_grad` save-restore
   pattern in run_multi). Read `qa_loss_multi` (~503) to reuse how logits are computed with memory.

## Deliverables
- Edit train_v4.py only (plus a new small helper module if cleaner). Keep a backup: train_v4.py.bak_pref.
- `python3 -m py_compile train_v4.py` must pass.
- Write `ops/evals/pref_twin_smoke.py`: builds one multifact episode from dataset/multifact_train_nearmiss.jsonl,
  prints the two twin episodes' message lists, the 4 strings (told chosen/rejected, never chosen/rejected), and checks the
  value is absent from the never twin. It must NOT load the model (pure data check) so it runs in seconds.
- Write a short summary of the changes (functions touched, line numbers, any assumption) to
  handoff/discuss/c1_codex_result.md.
