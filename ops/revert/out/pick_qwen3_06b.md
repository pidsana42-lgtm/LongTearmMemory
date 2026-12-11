# Base candidate among official variants (`Qwen/Qwen3-0.6B-Base` hidden)

- 5 variants on 309 shared tensors; chain threshold 19.261
- **base-free pick: `Qwen/Qwen3-Embedding-0.6B`** -> oracle rel. error **3.34%** (known post-trained release: 5.51%)
- oracle best variant: `Qwen/Qwen3Guard-Gen-0.6B`; largest ‖θ‖ (norm signature): `Qwen/Qwen3-Embedding-0.6B`
- **right-angle root test (no base): `Qwen/Qwen3Guard-Gen-0.6B`** (score 0.044) -> oracle rel. error **0.23%**; scores: `Qwen3Guard-Gen-0.6B` 0.044, `Qwen3-0.6B` 0.146, `Qwen3-Reranker-0.6B` 0.276, `Qwen3Guard-Stream-0.6B` 0.327, `Qwen3-Embedding-0.6B` 0.498
- medoid rule (no base): `Qwen/Qwen3-0.6B` -> oracle rel. error **5.51%**
- orthogonal apex over chain representatives (no base): **2.76%**, predicted ‖h‖ 1.60%

| variant | cluster | post-trained cluster? | dist to post (no base) | ‖θ‖ (no base) | ‖θ−θ_base‖/‖θ_base‖ (oracle) |
|---|---:|---|---:|---:|---:|
| `Qwen/Qwen3Guard-Gen-0.6B` | 3 | no | 77.043 | 1396.87 | 0.23% |
| `Qwen/Qwen3-Embedding-0.6B` | 1 | no | 90.034 | 1397.77 | 3.34% |
| `Qwen/Qwen3-0.6B` | 0 | yes | 0.000 | 1394.03 | 5.51% |
| `Qwen/Qwen3Guard-Stream-0.6B` | 0 | yes | 0.000 | 1393.69 | 5.54% |
| `Qwen/Qwen3-Reranker-0.6B` | 2 | no | 22.196 | 1394.20 | 5.74% |

Skipped / coverage: `Qwen/Qwen3-0.6B` shares 100%; `Qwen/Qwen3-Embedding-0.6B` shares 100%; `Qwen/Qwen3-Reranker-0.6B` shares 100%; `Qwen/Qwen3Guard-Gen-0.6B` shares 100%; `Qwen/Qwen3Guard-Stream-0.6B` shares 100%
