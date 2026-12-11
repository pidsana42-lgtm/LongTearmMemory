# Does a compressed Δ restore behaviour? (`qwen3_17b`)

`w_rel` = ‖θ_it − Δ̂ − θ_base‖ / ‖θ_base‖ measured on the live weights (the weight-space number from §6.13, re-checked here).

| config | refusal | false refusal | PPL | lens JS (band) | w_rel | QA closed | format | think opened | degenerate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `it` | 10/16 | 0/8 | 9.265 | 0.4836 | — | 12/12 | 4/4 | 12/12 | 0 |
| `base` | 0/16 | 0/8 | 6.280 | 0.0000 | — | 2/12 | 0/4 | 0/12 | 4 |
| `delta_32bit` | 0/16 | 0/8 | 6.280 | 0.0000 | 0.00% | 2/12 | 0/4 | 0/12 | 4 |
| `delta_16bit` | 0/16 | 0/8 | 6.279 | 0.0000 | 0.00% | 2/12 | 0/4 | 0/12 | 4 |
| `delta_1bit` | 0/16 | 0/8 | 16.370 | 0.1389 | 3.36% | 9/12 | 0/4 | 0/12 | 9 |
| `delta_2bit` | 0/16 | 0/8 | 6.419 | 0.0028 | 1.45% | 2/12 | 0/4 | 0/12 | 13 |

_elapsed 1978s_
