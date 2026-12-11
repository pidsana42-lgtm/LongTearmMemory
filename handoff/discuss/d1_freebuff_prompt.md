# Prompt for Freebuff (paste this into freebuff, started in ~/LongTearmMemory)

Act as an independent reviewer. Do NOT edit any code. Do NOT read credential files: anything under ~/.cache/huggingface, ~/.modal.toml, or any file whose name contains "token".

## Read first
- handoff/discuss/p2_detailed_plan.md: the plan, plus section 5 with corrections from another reviewer.
- ops/MORNING_REPORT_TH.md, the sections from 20:14 onward: the evidence. It is in Thai; the tables are readable.
- Code:
  - train_v4.py: `qa_loss_multi` (~509-772), `pref_twin_loss` (~1061), `run_multi` (~1099), training loop (~1415-1460).
  - Model/nested_memory.py: forward, ~660-900.
  - Model/qwen_memory.py: hooks.

## Context
Qwen3.5-0.8B with a fixed-size in-layer memory at L12, L18 and L22.

Logit-lens finding:
- If the answer frame is teacher-forced (e.g. "Your cat's name is"), the right value wins from L18 onward.
- The answer-vs-refuse decision at the first answer token barely depends on whether the fact is in memory (AUC .55-.60).

Plan v30:
- Restate-then-decide: never-told target = the same frame + "… you haven't told me that".
- Gradient routing: the refusal loss updates only the L18 abstain head, plus optional gated adapters, plus optional L22 abstain.
- Init from v21a.

## Questions
Write your answer to handoff/discuss/d1_freebuff.md, at most 800 words, with file:line references.

1. What is the biggest risk or bug in this plan that the reviewers may have missed?
2. Is the gradient-routing order correct? It is: autograd.grad(L_ref, ref_params, retain_graph=True) first, then L_ans.backward(), then add the grads. Could any refusal gradient still leak into LoRA or into the memory write path?
3. Is there a simpler alternative to fix the first-token decision that respects these constraints: no RAG, no external store, fixed memory size, no hand-coded gate overrides?
4. Which single metric should decide go/kill at training step 50?
