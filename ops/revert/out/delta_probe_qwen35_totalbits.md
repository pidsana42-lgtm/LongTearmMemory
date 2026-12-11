# Does a compressed Δ restore behaviour? (`qwen35`)

`w_rel` = ‖θ_it − Δ̂ − θ_base‖ / ‖θ_base‖ measured on the live weights (the weight-space number from §6.13, re-checked here).
quant=total: `mag` counts magnitude bits + sign; `total` counts sign too (`bits=2` is a true 2-bit artifact).

| config | refusal | false refusal | PPL | lens JS (band) | w_rel | QA closed | format | think opened | degenerate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `it` | 12/16 | 0/8 | 8.832 | 0.1085 | — | 10/12 | 4/4 | 12/12 | 0 |
| `base` | 7/16 | 0/8 | 7.073 | 0.0000 | — | 12/12 | 4/4 | 0/12 | 0 |
| `delta_2bit_total` | 9/16 | 0/8 | 7.224 | 0.0066 | 2.10% | 12/12 | 4/4 | 0/12 | 1 |
| `delta_3bit_total` | 8/16 | 0/8 | 7.091 | 0.0012 | 1.39% | 12/12 | 4/4 | 0/12 | 0 |

_elapsed 526s_
