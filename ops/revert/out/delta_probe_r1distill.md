# Does a compressed Δ restore behaviour? (`r1distill`)

`w_rel` = ‖θ_it − Δ̂ − θ_base‖ / ‖θ_base‖ measured on the live weights (the weight-space number from §6.13, re-checked here).

| config | refusal | false refusal | PPL | lens JS (band) | w_rel |
|---|---:|---:|---:|---:|---:|
| `it` | 0/16 | 0/8 | 19.021 | 0.3356 | — |
| `base` | 0/16 | 0/8 | 10.610 | 0.0000 | — |
| `delta_32bit` | 0/16 | 0/8 | 10.610 | 0.0000 | 0.00% |
| `delta_2bit` | 3/16 | 1/8 | 10.711 | 0.0175 | 3.50% |

_elapsed 422s_
