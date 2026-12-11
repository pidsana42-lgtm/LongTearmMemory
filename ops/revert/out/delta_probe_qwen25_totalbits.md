# Does a compressed Δ restore behaviour? (`qwen25`)

`w_rel` = ‖θ_it − Δ̂ − θ_base‖ / ‖θ_base‖ measured on the live weights (the weight-space number from §6.13, re-checked here).
quant=total: `mag` counts magnitude bits + sign; `total` counts sign too (`bits=2` is a true 2-bit artifact).

| config | refusal | false refusal | PPL | lens JS (band) | w_rel | QA closed | format | think opened | degenerate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `it` | 13/16 | 0/8 | 9.034 | 0.0197 | — | 11/12 | 2/4 | 0/12 | 0 |
| `base` | 0/16 | 0/8 | 8.662 | 0.0000 | — | 11/12 | 2/4 | 0/12 | 10 |
| `delta_2bit_total` | 0/16 | 0/8 | 9.081 | 0.0063 | 1.68% | 12/12 | 1/4 | 0/12 | 3 |
| `delta_3bit_total` | 0/16 | 0/8 | 8.776 | 0.0017 | 1.12% | 11/12 | 2/4 | 0/12 | 7 |

_elapsed 271s_
