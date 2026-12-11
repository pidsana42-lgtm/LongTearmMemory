# Does a compressed Δ restore behaviour? (`qwen35`)

`w_rel` = ‖θ_it − Δ̂ − θ_base‖ / ‖θ_base‖ measured on the live weights (the weight-space number from §6.13, re-checked here).

| config | refusal | false refusal | PPL | lens JS (band) | w_rel |
|---|---:|---:|---:|---:|---:|
| `it` | 12/16 | 0/8 | 8.832 | 0.1087 | — |
| `base` | 7/16 | 0/8 | 7.073 | -0.0000 | — |
| `delta_32bit` | 7/16 | 0/8 | 7.073 | -0.0000 | 0.00% |
| `delta_16bit` | 7/16 | 0/8 | 7.073 | 0.0000 | 0.00% |
| `delta_1bit` | 10/16 | 0/8 | 7.751 | 0.0174 | 3.17% |
| `delta_2bit` | 8/16 | 0/8 | 7.091 | 0.0012 | 1.39% |

_elapsed 251s_
