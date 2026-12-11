# MoTHer vs right-angle test (`Qwen/Qwen2.5-1.5B`)

11 releases; 337 shared tensors; MoTHer: 112 attention tensors, kurtosis on 28

| setting | method | root picked | its distance to base (oracle) | base picked? |
|---|---|---|---:|---|
| base hidden | MoTHer | `Qwen2.5-1.5B-Instruct` | 0.80% | — |
| base hidden | MoTHer (rev) | `atomic-to-composite-qwen2.5-1.5b-sft-atomic` | 20.03% | — |
| base hidden | kurtosis min | `atomic-to-composite-qwen2.5-1.5b-sft-atomic` | 20.03% | — |
| base hidden | kurtosis max | `Qwen2.5-1.5B-Instruct` | 0.80% | — |
| base hidden | right-angle (ours) | `Qwen2.5-1.5B-Instruct` | 0.80% | — |
| base hidden | right-angle v2, collinear chains (ours) | `Qwen2.5-1.5B-Instruct` | 0.80% | — |
| base hidden | right-angle core (ours) | `Qwen2.5-1.5B-Instruct` | 0.80% | — |
| base hidden | right-angle combined, PRE-REGISTERED (ours) | `Qwen2.5-1.5B-Instruct` | 0.80% | — |
| base hidden | ORACLE best release | `Qwen2.5-1.5B-Instruct` | 0.80% | — |
| base included | MoTHer | `Qwen2.5-1.5B-Instruct` | 0.80% | no |
| base included | MoTHer (rev) | `atomic-to-composite-qwen2.5-1.5b-sft-atomic` | 20.03% | no |
| base included | kurtosis min | `atomic-to-composite-qwen2.5-1.5b-sft-atomic` | 20.03% | no |
| base included | kurtosis max | `Qwen2.5-1.5B-Instruct` | 0.80% | no |
| base included | right-angle (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle v2, collinear chains (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle core (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle combined, PRE-REGISTERED (ours) | `<BASE>` | 0.00% | yes |
| base included | MoTHer tree | 10/11 edges leave the base | | |


Screen: {"candidates": 150, "readable": 148, "it_chain": 51, "near_base": 86, "heavy": 11}

rc=0
