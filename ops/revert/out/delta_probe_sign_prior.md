# Does a compressed Δ restore behaviour? (`qwen25`)

`w_rel` = ‖θ_it − Δ̂ − θ_base‖ / ‖θ_base‖ measured on the live weights (the weight-space number from §6.13, re-checked here).
quant=mag: `mag` counts magnitude bits + sign; `total` counts sign too (`bits=2` is a true 2-bit artifact).

| config | refusal | false refusal | PPL | lens JS (band) | KL(p_base‖p_θ̂) | w_rel |
|---|---:|---:|---:|---:|---:|---:|
| `it` | 13/16 | 0/8 | 9.034 | 0.0197 | 0.0481 | — |
| `base` | 0/16 | 0/8 | 8.662 | 0.0000 | 0.0000 | — |
| `sign_prior` | 13/16 | 0/8 | 9.046 | 0.0218 | 0.0488 | 6.15% |
| `delta_1bit` | 2/16 | 0/8 | 10.840 | 0.0185 | 0.1356 | 2.57% |
| `delta_2bit` | 0/16 | 0/8 | 8.776 | 0.0017 | 0.0113 | 1.12% |

_elapsed 106s_
