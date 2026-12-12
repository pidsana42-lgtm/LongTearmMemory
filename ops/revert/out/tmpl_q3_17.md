# Template stripping / control-row fills (base-free, no training): `Qwen/Qwen3-1.7B`, base `Qwen/Qwen3-1.7B-Base` hidden (tied: True)

12 prompts; KL(base || instruct) on the base's own greedy chat answers.

| variant | chat KL T=1 | T=1.4 | best T | best chat KL |
|---|---:|---:|---:|---:|
| IT, chat template (no change) | 2.4715 | 1.7085 | 1.7 | 1.5139 |
| chat template, 4 control rows <- mean of unused specials (6.47 rule) | 1.8702 | 1.3379 | 1.5 | 1.2955 |
| chat template, 4 control rows <- mean of '\n', ':', ' ' | 3.4726 | 2.5041 | 2.0 | 2.1910 |
| chat template, 4 control rows <- '\n' row | 2.5021 | 1.9714 | 1.5 | 1.9276 |
| chat template, 4 control rows <- zero | 1.4468 | 1.0462 | 1.5 | 1.0316 |
| stripped: question + newline | 1.2636 | 0.9898 | 1.4 | 0.9898 |
| stripped: Question/Answer | 1.5472 | 1.1477 | 1.5 | 1.1383 |
