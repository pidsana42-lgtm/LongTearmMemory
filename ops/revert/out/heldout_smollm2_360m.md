# MoTHer vs right-angle test (`HuggingFaceTB/SmolLM2-360M`)

8 releases; 289 shared tensors; MoTHer: 128 attention tensors, kurtosis on 32

| setting | method | root picked | its distance to base (oracle) | base picked? |
|---|---|---|---:|---|
| base hidden | MoTHer | `SmolLM2-360M-Full_ORPO_20251225_062447-merged` | 1.20% | — |
| base hidden | MoTHer (rev) | `SmolLM2-360M-Eagle` | 52.42% | — |
| base hidden | kurtosis min | `SmolLM2-360M-Eagle` | 52.42% | — |
| base hidden | kurtosis max | `SmolLM2-360M-Full_ORPO_20251225_062447-merged` | 1.20% | — |
| base hidden | right-angle (ours) | `SmolLM2-360M-Eagle` | 52.42% | — |
| base hidden | right-angle v2, collinear chains (ours) | `SmolLM2-360M-Full_ORPO_20251225_062447-merged` | 1.20% | — |
| base hidden | right-angle core (ours) | `SmolLM2-360M-Full_ORPO_20251225_062447-merged` | 1.20% | — |
| base hidden | right-angle combined, PRE-REGISTERED (ours) | `SmolLM2-360M-Full_ORPO_20251225_062447-merged` | 1.20% | — |
| base hidden | ORACLE best release | `SmolLM2-360M-Full_ORPO_20251225_062447-merged` | 1.20% | — |
| base included | MoTHer | `<BASE>` | 0.00% | yes |
| base included | MoTHer (rev) | `SmolLM2-360M-Eagle` | 52.42% | no |
| base included | kurtosis min | `SmolLM2-360M-Eagle` | 52.42% | no |
| base included | kurtosis max | `<BASE>` | 0.00% | yes |
| base included | right-angle (ours) | `SmolLM2-360M-Eagle` | 52.42% | no |
| base included | right-angle v2, collinear chains (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle core (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle combined, PRE-REGISTERED (ours) | `<BASE>` | 0.00% | yes |
| base included | MoTHer tree | 8/8 edges leave the base | | |


Screen: {"candidates": 81, "readable": 81, "it_chain": 5, "near_base": 68, "heavy": 8}

rc=0
