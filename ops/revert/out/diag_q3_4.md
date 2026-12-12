# Chat-KL diagnostics and extra base-free variants: `Qwen/Qwen3-4B` (base `Qwen/Qwen3-4B-Base` hidden, scoring only)

48 prompts; T* = 1.4 (instruct val PPL); steering layer 18 of 36; tied True

| variant | KL T=1 | KL T* | pos 0-4 | 5-9 | 10-19 | 20-47 |
|---|---:|---:|---:|---:|---:|---:|
| IT, chat template | 2.2116 | 1.5761 | 8.602 | 1.669 | 0.936 | 0.534 |
| rule A: q + newline | 1.2499 | 1.0404 | 3.780 | 1.440 | 0.825 | 0.557 |
| A variant: q (no newline) | 1.3739 | 1.1235 | 3.912 | 1.810 | 0.895 | 0.585 |
| A variant: q + 2 newlines | 1.1627 | 0.9730 | 4.077 | 1.140 | 0.701 | 0.486 |
| unused-mean rows: input side only | 2.1185 | 1.5128 | 8.344 | 1.584 | 0.876 | 0.508 |
| unused-mean rows: output side only | 2.1974 | 1.5676 | 8.601 | 1.666 | 0.927 | 0.523 |
| unused-mean rows: both | 2.0929 | 1.5007 | 8.342 | 1.578 | 0.863 | 0.493 |
| gated contrast a=0.25 (on rule A) | 1.3935 | 1.1003 | 4.142 | 1.479 | 0.851 | 0.579 |
| chat steering removed at L/2 (on rule A) | nan | nan | nan | nan | nan | nan |

KL at T* by target-token category (mean per token / tokens / share of total):

| variant | content | function word | punct/markdown | whitespace/newline | eos |
|---|---:|---:|---:|---:|---:|
| IT, chat template | 2.179 / 1414 / 85% | 0.826 / 88 / 2% | 0.795 / 68 / 1% | 0.576 / 734 / 12% | - |
| rule A: q + newline | 1.449 / 1414 / 85% | 0.358 / 88 / 1% | 0.387 / 68 / 1% | 0.395 / 734 / 12% | - |
