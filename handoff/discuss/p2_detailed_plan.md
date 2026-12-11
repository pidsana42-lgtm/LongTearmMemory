# p2 — Detailed fix plan: restate-then-decide + gradient routing (2026-12-04 21:20)

## 0. Evidence this plan rests on
- Logit lens (ops/evals/logit_lens.py, 90 told Qs, v21a/v26a): with the answer frame forced ("ชื่อแมวของคุณคือ"), the gold value is
  top-1 among the episode's told values in 72-79% of cases from L18 on (≤L17 .20-.38; chance .26). The memory binds when the read
  query is statement-shaped.
- At the first answer token (question-shaped query) the answer-vs-refusal log-odds drops at L18 for told AND value-removed twins alike;
  final AUC told-vs-twin .55-.58. The decision is taken where the read is worst.
- layer_probe: L18 p_found AUC told-vs-twin .75 (v21a) → .58 (v26a): SFT refusal training damaged the abstain head. Ablate L18 → model
  answers more; ablate L12 → answers less. Memory output norm ≈ 68% of h at L18, nearly identical told vs twin.
- Literature: Cheng et al. 2024 (SFT refusal → over-conservative), Gradient Routing (Cloud et al. 2024), ReFT (Wu et al. 2024),
  LoFiT (Yin et al. 2024), Prakash et al. 2024 (fine-tuning strengthens existing circuits), Ferrando et al. 2025 / Arditi et al. 2024
  (a learned known/unknown or refusal direction controls refusal).

## 1. Design
### 1a. Restate-then-decide answer format (target change only)
- told  target: the existing multifact answer `a` (already "frame + value + ending").
- never target: `a_B[:a_B.find(v_B)] + REF_TAIL`, i.e. the SAME frame the question implies, then a refusal tail.
  TH tail "… คุณยังไม่ได้บอกผมครับ"; EN tail "… you haven't told me that." Frame from the never question's own scenario answer template.
- Never sources (no near-miss items, whose answers have no frame):
  (i) value-removed TWIN of a told item (same question; memory rebuilt without the messages containing v; state DETACHED, as in
      pref_twin_loss after the f1 fixes) — strongest signal, the only difference is memory content;
  (ii) pool question from another scenario (CTX_NEVER path), HARD_NEG = 0.

### 1b. Gradient routing (Cloud et al.), training-time only — no inference-time override
Split each episode loss into
- L_ans : told QA items (CE on the full answer) + read/JEPA terms           → ALL trainable params (LoRA L6-23, memory)
- L_ref : never items (CE on the restated refusal)                          → ONLY the "refusal path": abstain head of each memory
          layer (conf_x, conf_mlp, conf_w3/w5, e_absent, near_*) [+ in arm B a rank-4 adapter on L19-23 only]
- L_pf  : PF_LOSS BCE on p_found (told=1, twin/never=0) at the VALUE SLOT     → abstain head only
Implementation: total = L_ans + λ_pf·L_pf is backpropagated normally; L_ref is applied with
`torch.autograd.grad(L_ref, refusal_params, retain_graph=False)` and the grads are added to `.grad` of those params only.
(Alternative: detach hooks; autograd.grad is simpler and exact.)
### 1c. Focus the decision loss at the value slot (ReFT/LoFiT idea)
- p_found BCE and the never CE weight are concentrated on the tokens from the value slot onward (frame tokens get weight 0.3).

## 2. Arms (Modal L4, stoncap42, init v21a, 100 steps, accum 8, lr 1.5e-4, eval every 50)
| arm | restate | routing | refusal params |
|---|---|---|---|
| v30a | yes | yes | abstain heads only |
| v30b | yes | yes | abstain heads + rank-4 adapter L19-23 |
| v30c | yes | no  | everything (isolates the routing effect) |
Other env: v21a config + NEVER_W=1, CTX_NEVER=0.5, HARD_NEG=0, NEARMISS_*=0, PREF_TWIN=0.

## 3. Phase gates
- P0 (running): value-slot told-vs-twin AUC (p over told values / L18 p_found / entropy). ≥ .80 → go. < .70 → Plan B (F1/F2 query–key alignment).
- P1 (zero-training): force the restated frame for told and never-told Qs on v21a → recall/refusal upper bound.
- P2: implement + Fable/Codex review + 2-step backward smoke on Modal (lesson from v29a) → launch arms.
- P3 eval at s50/s100 (Modal bf16, same platform for all): never_told n=120, recall_diag, value lens, layer_probe pf AUC.
  Success: refusal ≥ .60, leak ≤ .15, invented ≤ .30, recall ≥ .45, pf AUC (value slot) ≥ .80.
- P4: Mac fp32 never_told + chat_demo 16 + capacity + cross-user → release criteria.

## 4. Risks
- Frame for never questions may itself hallucinate structure (e.g. "your sister's name is…" when no sister exists) — acceptable,
  ends in refusal; check chat_demo wording.
- Routing too strict: abstain head may be too weak to emit refusals → arm v30b.
- Twin rebuild doubles write compute (~+30% step time); detached states keep memory flat.
- Classifier: restated refusals contain "ไม่ได้บอก"/"haven't told" → counted as refusal (verify on samples).


## 5. Revisions after Fable f3 (handoff/discuss/f3_fable.md) — verified against code
- L12/L22 have NO abstain head (Model/qwen_memory.py:122 pops MEM_ABSTAIN unless MEM_ABSTAIN_ALL=1) → routed refusal params = L18 abstain head only.
- v30b adapter must be GATED by L18: Δh = (1 − p_found_L18)·B A h, B zero-init (like L22_SILENCE, qwen_memory.py:173-180); a free adapter would learn style-based refusal (the v26a failure).
- Frame tokens weight 0 in the refusal loss (told items teach the frame).
- Routing order at train_v4.py:~1434: g = autograd.grad(L_ref/accum, ref_params, retain_graph=True, allow_unused=True); then (L_ans/accum).backward(); then add g into .grad.
- Twin-never items: factor pref_twin_loss rebuild into a helper returning the DETACHED twin state; call after the item loop; never rebuild under no_grad.
- PF_LOSS moves to the value slot (frame-end position, prefix-matched for Thai); move the told-value unlikelihood term there too.
- Init v21a (pf AUC .75 vs .58).
- Kill/continue metric at s50: told-vs-twin decision AUC at the value slot, log p(gold first tok) − log p(first tail tok), teacher-forced to the frame, 90 twin pairs: continue ≥ .75 and rising, kill < .65; guard told answer rate ≥ .4.
- REFUSE_V2 must match the new tails ("… คุณยังไม่ได้บอกผมครับ", "you haven't told me that") — check on samples.
- Phase 0 re-run with twin/empty controls for the value lens and the pf off-by-one fixed (logit_lens.py vpos).

## 6. Revisions after Freebuff d1 (handoff/discuss/d1_freebuff.md) — verified
- ADOPTED decision metric at s50: score = min(gen_told, gen_twin) with REAL greedy generation on told vs value-removed-twin pairs
  (ops/evals/twin_gen.py). Continue ≥ .30 and above v21a s0; kill < .20 or either side < .10. Value-slot AUC = mechanism check only.
- Fixed: vk=0 guard (would silently decide at the first token); restated never items always never=True; twin skipped when the value
  is not literally in any message (paraphrased retell; measured: 2422/2422 original messages contain the value literally; retell rare).
- Not adopted: "gate/kl leak" — NEVER_HINGE_OFF=1 already removes the hinge on never items; kl and gate-BCE are computed on a
  general prompt and are label-independent (Fable f3 also said keep them in L_ans). "frame in the question" changes the chat format
  for real users → rejected; restate-in-answer keeps normal chat.

- 22:00 baseline twin_gen v21a (n=90): gen_told .411, gen_twin .478, score_min .411, twin_leak .133 → gate RAISED:
  continue at s50 only if score_min ≥ .45 and rising; kill < .35 or either side < .15.
- smk30d (routing + L22 abstain + twins) passed 2 steps, no error. smk30b delayed by HF 429 rate limit (kernels download).
