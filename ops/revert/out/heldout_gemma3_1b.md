# MoTHer vs right-angle test (`unsloth/gemma-3-1b-pt`)

5 releases; 339 shared tensors; MoTHer: 104 attention tensors, kurtosis on 26

| setting | method | root picked | its distance to base (oracle) | base picked? |
|---|---|---|---:|---|
| base hidden | MoTHer | `gemma-text-to-sql` | 0.69% | — |
| base hidden | MoTHer (rev) | `Gemma3-open-code` | 1.87% | — |
| base hidden | kurtosis min | `Gemma3-open-code` | 1.87% | — |
| base hidden | kurtosis max | `gemma-text-to-sql` | 0.69% | — |
| base hidden | right-angle (ours) | `gemma-3-1b-it` | 42.60% | — |
| base hidden | right-angle v2, collinear chains (ours) | `gemma-text-to-sql` | 0.69% | — |
| base hidden | right-angle core (ours) | `gemma-text-to-sql` | 0.69% | — |
| base hidden | right-angle combined, PRE-REGISTERED (ours) | `gemma-text-to-sql` | 0.69% | — |
| base hidden | ORACLE best release | `gemma-text-to-sql` | 0.69% | — |
| base included | MoTHer | `<BASE>` | 0.00% | yes |
| base included | MoTHer (rev) | `Gemma3-open-code` | 1.87% | no |
| base included | kurtosis min | `Gemma3-open-code` | 1.87% | no |
| base included | kurtosis max | `<BASE>` | 0.00% | yes |
| base included | right-angle (ours) | `gemma-3-1b-it` | 42.60% | no |
| base included | right-angle v2, collinear chains (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle core (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle combined, PRE-REGISTERED (ours) | `<BASE>` | 0.00% | yes |
| base included | MoTHer tree | 4/5 edges leave the base | | |


Screen: {"candidates": 77, "readable": 76, "it_chain": 40, "near_base": 32, "heavy": 4}

rc=0
