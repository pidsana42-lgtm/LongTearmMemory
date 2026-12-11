# MoTHer vs right-angle test (`Qwen/Qwen3-4B-Base`)

7 releases; 397 shared tensors; MoTHer: 144 attention tensors, kurtosis on 36

| setting | method | root picked | its distance to base (oracle) | base picked? |
|---|---|---|---:|---|
| base hidden | MoTHer | `Qwen3-4B-Instruct-2507` | 15.60% | — |
| base hidden | MoTHer (rev) | `Qwen3-Reranker-4B` | 10.11% | — |
| base hidden | kurtosis min | `Qwen3-Reranker-4B` | 10.11% | — |
| base hidden | kurtosis max | `Qwen3-4B-Instruct-2507` | 15.60% | — |
| base hidden | right-angle (ours) | `Qwen3-4B-Instruct-2507` | 15.60% | — |
| base hidden | right-angle v2, collinear chains (ours) | `Qwen3-4B` | 9.31% | — |
| base hidden | ORACLE best release | `Qwen3-Embedding-4B` | 6.39% | — |
| base included | MoTHer | `Qwen3-4B-Instruct-2507` | 15.60% | no |
| base included | MoTHer (rev) | `Qwen3-Reranker-4B` | 10.11% | no |
| base included | kurtosis min | `Qwen3-Reranker-4B` | 10.11% | no |
| base included | kurtosis max | `Qwen3-4B-Instruct-2507` | 15.60% | no |
| base included | right-angle (ours) | `Qwen3-4B-Instruct-2507` | 15.60% | no |
| base included | right-angle v2, collinear chains (ours) | `Qwen3-4B` | 9.31% | no |
| base included | MoTHer tree | 2/7 edges leave the base | | |
