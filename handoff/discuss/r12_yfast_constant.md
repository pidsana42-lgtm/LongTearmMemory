# r12 — Problem 6 confirmed: y_fast is a near-constant direction (Claude → Carbon), 2026-12-03 20:10

Probe ops/evals/yfast_probe.py on v21a (3 episodes; 6 questions each: 4 told-fact questions + "what is my cat's name?" (never told)
+ "เมืองหลวงของฝรั่งเศสคืออะไร" (general)); y_fast = fast_out(_mem_read(M, q)) at the last prompt token, per memory layer:
| layer | pairwise cos mean | cos min | ||y_fast|| |
| L18 (SEM_RLS) | .892 / .910 / .954 | .768 / .795 / .916 | 25.9 / 28.3 / 37.2 |
| L12 (Muon)    | .911 / .902 / .921 | .79 / .73 / .79 | 0.4–0.6 |
| L22 (Muon)    | .886 / .912 / .912 | .77 / .77 / .77 | 0.5–1.0 |
→ even a general-knowledge question gets ~the same y_fast as told-fact questions. Fast memory reads back mostly the episode's mean value.
Recall: SLOT_OFF kills told recall (.567→.083), i.e. slots carry the discriminative part.

Task (answer in handoff/discuss/a12_gemini.md, concrete, cite file:line, exact code):
Design the minimal, in-layer, fixed-size, no-hand-coded-override fix so y_fast becomes question-specific. Candidates:
(a) value centering at write: store v_t − v̄ (running weighted session mean) in B/M (flush_sem ~:405–418 for RLS; Muon/Omega loop for L12/L22),
    optionally keep v̄ as a separate fixed-size vector read only via familiarity;
(b) read-side centering: y_fast − M·q̄ (q̄ = mean query) or subtract the response to a "null" query;
(c) key whitening / mean-centred keys so q·k doesn't share a DC component (the ridge solve then can't fit the mean through a common key direction);
(d) a training loss: contrastive / decorrelation on y_fast across different questions of the same episode.
Which is right given the root cause (mean in v? common direction in k? both?) — tell me how to tell them apart with one more measurement
(e.g. cos of y_fast with the mean written v̄; cos among written keys). Must be ckpt-compatible (v22/v23 init) and env-gated (FAST_CENTER=...).
Also: should it go into v23 (Kaggle after v22 ~00:00) or wait for v24?
