# Base candidate among official variants (`Qwen/Qwen3-4B-Base` hidden)

- 7 variants on 397 shared tensors; chain threshold 46.547
- **base-free pick: `Qwen/Qwen3-4B-Thinking-2507`** -> oracle rel. error **17.63%** (known post-trained release: 9.31%)
- oracle best variant: `Qwen/Qwen3-Embedding-4B`; largest ‖θ‖ (norm signature): `Qwen/Qwen3-Embedding-4B`
- **right-angle root test (no base): `Qwen/Qwen3-4B-Instruct-2507`** (score 0.251) -> oracle rel. error **15.60%**; scores: `Qwen3-4B-Instruct-2507` 0.251, `Qwen3-4B` 0.303, `Qwen3Guard-Stream-4B` 0.305, `Qwen3-Reranker-4B` 0.356, `Qwen3-Embedding-4B` 0.407, `Qwen3-4B-Thinking-2507` 0.440, `Qwen3Guard-Gen-4B` 0.445
- medoid rule (no base): `Qwen/Qwen3-4B` -> oracle rel. error **9.31%**
- orthogonal apex over chain representatives (no base): **8.44%**, predicted ‖h‖ 4.16%

| variant | cluster | post-trained cluster? | dist to post (no base) | ‖θ‖ (no base) | ‖θ−θ_base‖/‖θ_base‖ (oracle) |
|---|---:|---|---:|---:|---:|
| `Qwen/Qwen3-Embedding-4B` | 3 | no | 175.752 | 1560.47 | 6.39% |
| `Qwen/Qwen3-4B` | 0 | yes | 0.000 | 1543.71 | 9.31% |
| `Qwen/Qwen3Guard-Gen-4B` | 0 | yes | 0.000 | 1543.21 | 9.32% |
| `Qwen/Qwen3Guard-Stream-4B` | 0 | yes | 0.000 | 1542.39 | 9.35% |
| `Qwen/Qwen3-Reranker-4B` | 4 | no | 61.803 | 1544.94 | 10.11% |
| `Qwen/Qwen3-4B-Instruct-2507` | 1 | no | 255.464 | 1524.22 | 15.60% |
| `Qwen/Qwen3-4B-Thinking-2507` | 2 | no | 272.823 | 1513.59 | 17.63% |

Skipped / coverage: `Qwen/Qwen3-4B` shares 100%; `Qwen/Qwen3-4B-Instruct-2507` shares 100%; `Qwen/Qwen3-4B-Thinking-2507` shares 100%; `Qwen/Qwen3-Embedding-4B` shares 100%; `Qwen/Qwen3-Reranker-4B` shares 100%; `Qwen/Qwen3Guard-Gen-4B` shares 100%; `Qwen/Qwen3Guard-Stream-4B` shares 100%
