# Pre-registered rules A/B (base-free, no training): `Qwen/Qwen3-1.7B`, base `Qwen/Qwen3-1.7B-Base` hidden

dtype float32; tied True; T* = 1.4 from the instruct model's wikitext-2 val PPL. Chat KL(base || est) on base greedy answers.

| variant | neutral12 T=1 | neutral12 T* | extra36 T=1 | extra36 T* | all48 T* | all48 oracle-best T |
|---|---:|---:|---:|---:|---:|---:|
| IT, chat template | 2.2960 | 1.6327 | 2.2566 | 1.5702 | 1.5864 | 1.4311 (T=1.7) |
| rule A: no template (q + newline) | 1.2270 | 0.9824 | 1.0942 | 0.8766 | 0.9039 | 0.9039 (T=1.4) |
| rule B: zero control rows | 1.3296 | 0.9623 | 1.2100 | 0.8670 | 0.8916 | 0.8773 (T=1.5) |
| ref: Question/Answer prompt (paper B) | 1.5351 | 1.1479 | 1.4437 | 1.0691 | 1.0894 | 1.0806 (T=1.5) |
| ref: control rows <- mean unused specials | 1.7900 | 1.3024 | 1.7134 | 1.2120 | 1.2354 | 1.1935 (T=1.7) |
| secondary: self-contrast a=0.5, gated | 1.4521 | 1.0862 | 1.3388 | 0.9932 | 1.0172 | 1.0172 (T=1.4) |
| secondary: self-contrast a=1.0, gated | 1.7880 | 1.2907 | 1.7075 | 1.2190 | 1.2375 | 1.2169 (T=1.5) |
