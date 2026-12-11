# MoTHer vs right-angle test (`Qwen/Qwen3-0.6B-Base`)

5 releases; 309 shared tensors; MoTHer: 112 attention tensors, kurtosis on 28

| setting | method | root picked | its distance to base (oracle) | base picked? |
|---|---|---|---:|---|
| base hidden | MoTHer | `Qwen3Guard-Gen-0.6B` | 0.23% | — |
| base hidden | MoTHer (rev) | `Qwen3-Reranker-0.6B` | 5.74% | — |
| base hidden | kurtosis min | `Qwen3-Reranker-0.6B` | 5.74% | — |
| base hidden | kurtosis max | `Qwen3Guard-Gen-0.6B` | 0.23% | — |
| base hidden | right-angle (ours) | `Qwen3Guard-Gen-0.6B` | 0.23% | — |
| base hidden | right-angle v2, collinear chains (ours) | `Qwen3-0.6B` | 5.51% | — |
| base hidden | ORACLE best release | `Qwen3Guard-Gen-0.6B` | 0.23% | — |
| base included | MoTHer | `Qwen3Guard-Gen-0.6B` | 0.23% | no |
| base included | MoTHer (rev) | `Qwen3-Reranker-0.6B` | 5.74% | no |
| base included | kurtosis min | `Qwen3-Reranker-0.6B` | 5.74% | no |
| base included | kurtosis max | `Qwen3Guard-Gen-0.6B` | 0.23% | no |
| base included | right-angle (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle v2, collinear chains (ours) | `<BASE>` | 0.00% | yes |
| base included | MoTHer tree | 1/5 edges leave the base | | |
