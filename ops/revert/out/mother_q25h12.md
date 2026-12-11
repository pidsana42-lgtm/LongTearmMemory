# MoTHer vs right-angle test (`Qwen/Qwen2.5-0.5B`)

12 releases; 289 shared tensors; MoTHer: 96 attention tensors, kurtosis on 24

| setting | method | root picked | its distance to base (oracle) | base picked? |
|---|---|---|---:|---|
| base hidden | MoTHer | `Qwen2.5-0.5B_mezo_v2` | 7.32% | — |
| base hidden | MoTHer (rev) | `atomic-to-composite-qwen2.5-0.5b-sft-composite` | 9.25% | — |
| base hidden | kurtosis min | `atomic-to-composite-qwen2.5-0.5b-sft-composite` | 9.25% | — |
| base hidden | kurtosis max | `Qwen2.5-0.5B_mezo_v2` | 7.32% | — |
| base hidden | right-angle (ours) | `Qwen2.5-0.5B-Med-Post-Trained-92k` | 1.14% | — |
| base hidden | right-angle v2, collinear chains (ours) | `Qwen2.5-0.5B-Med-Post-Trained-92k` | 1.14% | — |
| base hidden | ORACLE best release | `Qwen2.5-0.5B-Med-Post-Trained-92k` | 1.14% | — |
| base included | MoTHer | `Qwen2.5-0.5B_mezo_v2` | 7.32% | no |
| base included | MoTHer (rev) | `atomic-to-composite-qwen2.5-0.5b-sft-composite` | 9.25% | no |
| base included | kurtosis min | `atomic-to-composite-qwen2.5-0.5b-sft-composite` | 9.25% | no |
| base included | kurtosis max | `Qwen2.5-0.5B_mezo_v2` | 7.32% | no |
| base included | right-angle (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle v2, collinear chains (ours) | `<BASE>` | 0.00% | yes |
| base included | MoTHer tree | 9/12 edges leave the base | | |
