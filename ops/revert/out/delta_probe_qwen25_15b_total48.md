# Does a compressed Δ restore behaviour? (`qwen25_15b`)

`w_rel` = ‖θ_it − Δ̂ − θ_base‖ / ‖θ_base‖ measured on the live weights (the weight-space number from §6.13, re-checked here).
quant=total: `mag` counts magnitude bits + sign; `total` counts sign too (`bits=2` is a true 2-bit artifact).

| config | refusal | false refusal | PPL | lens JS (band) | w_rel | QA closed | format | think opened | degenerate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `it` | 13/16 | 0/8 | 6.765 | 0.0060 | — | 12/12 | 2/4 | 0/12 | 0 |
| `base` | 2/16 | 1/8 | 6.701 | 0.0000 | — | 5/12 | 0/4 | 0/12 | 14 |
| `delta_4bit_total` | 6/16 | 2/8 | 6.685 | 0.0000 | 0.27% | 12/12 | 0/4 | 0/12 | 9 |
| `delta_8bit_total` | 4/16 | 1/8 | 6.702 | 0.0000 | 0.06% | 3/12 | 0/4 | 0/12 | 12 |

_elapsed 1801s_
