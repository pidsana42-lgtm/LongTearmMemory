# Does a compressed Δ restore behaviour? (`qwen25_15b`)

`w_rel` = ‖θ_it − Δ̂ − θ_base‖ / ‖θ_base‖ measured on the live weights (the weight-space number from §6.13, re-checked here).

| config | refusal | false refusal | PPL | lens JS (band) | w_rel | QA closed | format | think opened | degenerate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `it` | 13/16 | 0/8 | 6.765 | 0.0060 | — | 12/12 | 2/4 | 0/12 | 0 |
| `base` | 2/16 | 1/8 | 6.701 | 0.0000 | — | 5/12 | 0/4 | 0/12 | 14 |
| `delta_32bit` | 2/16 | 1/8 | 6.701 | 0.0000 | 0.00% | 5/12 | 0/4 | 0/12 | 14 |
| `delta_16bit` | 2/16 | 1/8 | 6.697 | 0.0000 | 0.00% | 5/12 | 0/4 | 0/12 | 14 |
| `delta_1bit` | 12/16 | 0/8 | 6.627 | 0.0008 | 0.65% | 12/12 | 3/4 | 0/12 | 0 |
| `delta_2bit` | 8/16 | 3/8 | 6.664 | 0.0001 | 0.36% | 12/12 | 0/4 | 0/12 | 10 |

_elapsed 1525s_
