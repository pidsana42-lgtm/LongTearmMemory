# r4 — p_found train/eval mismatch (Claude → Carbon), 2026-12-03 ~03:40
Your a3 3-toggle diag on v20c2 s100 (ops/evals/abstain_diag.py, results ops/evals/abstain_diag_v20c2.json):
- normal: refusal .20 leak .183 told .367; pf1 (L18 p_found forced 1): .167/.167/told .367 (recall unchanged -> abstain is NOT the recall cost, agreed);
  l22off: no-op because eval p_found never < .5.
- **Eval-mode p_found at the last prompt token = .921 for BOTH never and told questions** (ops/evals/gfam_probe.py: G_fam IS updated during live_episode, tr ~1.2-2.3).
- Checkpoint conf head ~untrained: conf_mlp.bias 2.497 (init 2.5), every conf_mlp weight |w| ~ .003-.006, conf_w3 -.0037 (softplus .69).
- Yet TRAIN logs (qa_loss_multi PF block, train_v4.py ~614-628) show pf_never = .131/.132 at s25 and s50 in BOTH the original run and the resumed run,
  with pf_never == pf_never_fork (all of p0..p0+3 equal). pf_told ~ .92.
=> With |w|~.005 the logit can only move -4.4 if some feature is ~1e3 in training. Suspect c2 (denominator M1 norm/sqrt(d_mem)+1e-4) or a degenerate
   M/G state in the never branch (Model/nested_memory.py ~566-580, 704-720) that does not occur in eval (no_grad, B=1, G_fam buffer).
Questions: (1) find in code exactly which feature/state differs between the training never-branch forward and eval generate; cite file:line.
(2) propose the minimal fix so the head learns from scale-stable features (e.g. clamp/log c2, layernorm feats) and the train signal equals eval.
Do NOT edit code or launch jobs. Answer in handoff/discuss/a4_gemini.md.
Also new flags already added (default off) in train_v4.py: NEVER_W, NEVER_HINGE_OFF, NT_CHECK.
