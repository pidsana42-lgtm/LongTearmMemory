# Pre-registered rules A/B (base-free, no training): `Qwen/Qwen3-4B`, base `Qwen/Qwen3-4B-Base` hidden

dtype float16; tied True; T* = 1.4 from the instruct model's wikitext-2 val PPL (12.14 vs 16.93 at T=1). Chat KL(base || est) on base greedy answers.

| variant | neutral12 T=1 | neutral12 T* | extra36 T=1 | extra36 T* | all48 T* | all48 oracle-best T |
|---|---:|---:|---:|---:|---:|---:|
| IT, chat template | 2.2316 | 1.6378 | 2.2050 | 1.5555 | 1.5761 | 1.4721 (T=1.7) |
| rule A: no template (q + newline) | 1.1839 | 1.0282 | 1.2719 | 1.0445 | 1.0404 | 1.0355 (T=1.3) |
| rule B: zero control rows | 1.5386 | 1.2014 | 1.4855 | 1.1097 | 1.1326 | 1.1326 (T=1.4) |
| ref: Question/Answer prompt (paper B) | 1.6625 | 1.3195 | 1.4973 | 1.1585 | 1.1988 | 1.1988 (T=1.4) |
| ref: control rows <- mean unused specials | 2.0806 | 1.5368 | 2.0970 | 1.4886 | 1.5007 | 1.4249 (T=1.7) |
| secondary: self-contrast a=0.5, gated | 1.4738 | 1.1469 | 1.6600 | 1.2369 | 1.2144 | 1.2144 (T=1.4) |
| secondary: self-contrast a=1.0, gated | 1.9291 | 1.3994 | 2.2113 | 1.5664 | 1.5246 | 1.4856 (T=1.5) |
