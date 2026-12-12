# Pre-registered rules A/B (base-free, no training): `Qwen/Qwen3-0.6B`, base `Qwen/Qwen3-0.6B-Base` hidden

dtype float32; tied True; T* = 1.1 from the instruct model's wikitext-2 val PPL. Chat KL(base || est) on base greedy answers.

| variant | neutral12 T=1 | neutral12 T* | extra36 T=1 | extra36 T* | all48 T* | all48 oracle-best T |
|---|---:|---:|---:|---:|---:|---:|
| IT, chat template | 1.5490 | 1.3771 | 1.5530 | 1.3864 | 1.3841 | 1.0174 (T=1.7) |
| rule A: no template (q + newline) | 0.7922 | 0.7096 | 0.7768 | 0.6916 | 0.6961 | 0.6306 (T=1.3) |
| rule B: zero control rows | 1.5499 | 1.4646 | 1.6581 | 1.5678 | 1.5420 | 1.4690 (T=1.3) |
| ref: Question/Answer prompt (paper B) | 0.8291 | 0.7410 | 0.7927 | 0.7089 | 0.7169 | 0.6560 (T=1.3) |
| ref: control rows <- mean unused specials | 1.2459 | 1.1058 | 1.2358 | 1.1021 | 1.1030 | 0.8694 (T=1.5) |
| secondary: self-contrast a=0.5, gated | 1.0735 | 0.9395 | 1.0076 | 0.8803 | 0.8951 | 0.7267 (T=1.4) |
| secondary: self-contrast a=1.0, gated | 1.5024 | 1.3172 | 1.3598 | 1.1891 | 1.2211 | 0.9004 (T=1.5) |
