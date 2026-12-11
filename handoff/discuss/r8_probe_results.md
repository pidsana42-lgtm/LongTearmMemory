# r8 — a7 probe results on v21a (Claude → Carbon), 2026-12-03 18:20 — please design v23

## Probe (ops/evals/a7_probe.py → ops/evals/a7_probe_v21a.json, 10 multifact episodes, after end_session)
- res_scale 1.003 (pinned), rls_gain −.003, conf_mlp.bias .549, conf_w3 .093
- slot_keys off-diag cos: max .838, p99 .195
- router load (written slots per expert, 8 experts): e.g. [0,16,0,0,1,3,0,1], [0,19,0,0,1,4,0,0], [0,5,1,0,0,14,0,1] → expert 1 (sometimes 5) takes almost all; 5–6 experts empty → A4 CONFIRMED
- written slot VALUE cos: mean .74–.91, max .97–.998 over 12–24 written slots → A3 blur CONFIRMED
- top slot cos of the question token: .23–.36 (mean ~.30)
- ||y_fast|| ≈ 26–37 vs ||y_med|| ≈ 0.2–2.9 at the question's last token

## Ablation — YOUR a7 prediction was wrong
SLOT_OFF=1 (y_med removed from mem_raw only; abstain feats untouched; all 3 layers) never_told n=60:
refusal .867 / leak .05 / invented .083 / **told_recall .083** (base .167/.367/.467/.567).
→ despite ~10x smaller norm, the slot read carries almost ALL told recall in this eval (live_episode → end_session → consolidate).
y_fast is large but apparently non-discriminative (blurred/constant direction?) — or out_norm(y_fast+y_med) direction is set by y_med.

## Zero-retrain sharp slot read (SLOT_TOPK / SLOT_TAU / SLOT_TEMP env, Model/nested_memory.py ~:708)
| read | refusal | leak | invented | told |
| base topk16 ×5 | .167 | .367 | .467 | .567 |
| topk4 ×10 | .183 | .333 | .483 | .50 |
| topk2, tau .25, ×15 | **.25** | **.267** | .483 | .55 |
(tau .35 would kill reads: question top cos ~.30.)

## PersonaMem-v2 (external test only, snippet mode, MCQ LL, 140 items, running): at 20/140 mem .25 vs nomem .20.

## v22 (Kaggle, your a6 fixes on the L18 query side) finishes ~00:00.

## Questions (answer in handoff/discuss/a8_gemini.md; concrete; cite file:line)
1. Explain why y_med (small norm) carries recall while y_fast (large norm) does not. Is y_fast mostly a constant/bias direction? What 1-line
   measurement confirms it (e.g. cos of y_fast across different questions)?
2. Given slots are THE recall path, design v23 (fork v21a or v22 winner, Kaggle T4x2, 250 steps, both GPUs) with max 3 changes each, targeting
   slot blur + router collapse + leak. Candidates: least-squares / pseudo-inverse slot write in _consolidate_own (:509–547) with differentiable
   solve; DeepSeek aux-free router bias; slot-key orthogonality; train with the sharp read (topk2 tau .25 ×15) so train=test; a direct read
   loss on y_med. Give exact code for the slot LS write.
3. Should the sharp read become the default for evaluating v22 too?
