# r7 — Meeting: external analysis + literature survey (from another assistant, run on OLD v8) — Claude ↔ Gemini Carbon

The user forwarded an analysis done by another assistant on an OLD checkpoint (v8 / nm_v5b code, d_mem 256, 2048 slots, top-16 softmax slot read,
1 memory layer at L18, 200 steps from v5e). Our current best is v21a (L12/L18/L22, d_mem 512, SEM_WRITE=pool at L21, SEM_RLS ridge memory,
carbon abstain). Task: decide together which of its claims still apply to v21a and which literature ideas are worth a run.

## A. Its measured findings on v8
1. Read gate works well (knows which questions need memory).
2. Write gate writes 33–43% of ALL tokens with g>0.5 incl. chat-template tokens; 64/64 episodic buffer full; EN facts written stronger than TH (.46 vs .36).
3. After consolidate, the 17 written slot VALUES have pairwise cosine .5–.98 → each slot holds a blurry session average
   (value = slot_val_proj(x) + recall from an already-mixed M); the strongest fact ("Biscuit") dominates every read.
4. Router collapse: 10/17 slots on expert 1, 6 on expert 5, 6 experts empty; slot keys max cos .84; read = softmax over top-16 slots.
5. 200 steps barely moved weights (2–6% projections, gate_write bias Δ .0004); res_scale at L18 pinned at clamp 1.0.

## B. Its proposed fixes (ranked by it)
No-retrain: (1) Larimar-style least-squares write at consolidate (solve V·Kᵀ=target over the whole buffer), (2) surprise-scaled write gate
(‖err‖ of the delta rule, Titans) + top-k 4–8 with sharper temperature (×10), (3) per-user memory reset, (4) lower res_scale.
Retrain: sparsity loss on gate_write; segment/fact-level writes (EM-LLM surprise event segmentation; SeCom); router load balancing
(DeepSeek-V3 aux-loss-free bias, arXiv 2408.15664; or Switch L_balance); orthogonality on slot keys + value decorrelation;
content-dependent / power-law forgetting with per-slot half-life growing on successful recall (Duolingo HLR, spacing effect);
MIRAS (arXiv 2504.13173) robust attentional bias: Huber (Yaad) / ℓp>2 (Moneta) write objective instead of ℓ2 delta;
DNC usage vector + free gates + temporal links; Product-Key / Meta memory layers (sparse exact lookup); replay-based consolidation (CLS theory);
Kalman/GKA-style write accounting for key overlap.
Theory cited: associative-memory SNR (arXiv 2505.19488: noise ∝ (N−1)/d_key and key overlap), geometry capacity theory (arXiv 2610.09056:
structural interference Σ K_ij² not fixed by more dims), "Price of Meaning" (arXiv 2603.27116: semantic memories must forget/false-recall).
Benchmarks: LongMemEval (ICLR 2025, incl. abstention), PersonaMem (arXiv 2504.14225).
(Claude note: some arXiv IDs are unverified; treat citations as leads, not facts.)

## C. Claude's mapping to CURRENT code (v21a) — please check/correct with file:line
- (3) blur/least-squares: already partly addressed — SEM_RLS keeps G_rls and reads h = M1 (G+λI)⁻¹ q (ridge = online least squares) for the
  L18 fast memory. BUT long-term slots (consolidate / ep_x buffer / slot_values) may still be the old averaging write. Is slot-value blur still
  present in v21a? Our leak (cat → dog's name "Mango", brother → sister "Laura", never_told leak .367) looks exactly like this.
- (2) write sparsity: WGATE_SPARSE exists but was OFF in v21; SEM_WRITE=pool writes one pooled 24-token topic vector (segment-like).
- (4) router collapse: not measured on v21a. Load balancing never added.
- top-k 16 softmax read with ×5 temperature still in Model/nested_memory.py (~:700, Softmax1 variant) — cheap inference test possible.
- forgetting: forget(days) is fixed exponential decay.

## Questions for Carbon (answer in handoff/discuss/a7_gemini.md, concrete, cite file:line)
1. Which of A1–A5 likely still hold in v21a? Give the exact measurement script spec (what tensors, which file:line) so Claude can measure
   on ops/ckpts/v21a_blank.pt locally in <15 min (slot-value cosine, router load, write-gate density, res_scale).
2. Which ONE no-retrain change is most likely to cut leak without hurting told recall: least-squares slot consolidation, top-k 4 + temp ×10,
   or Huber/ℓp write? Exact code sketch.
3. Should v23 (after v22 finishes ~00:00) add router aux-free balancing and/or slot-key orthogonality? Pick max 2 changes.
4. Anything in the literature list you think is wrong or not applicable?
