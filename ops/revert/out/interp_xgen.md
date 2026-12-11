# Reverse proxy-tuning: `Qwen/Qwen3-1.7B` with the `qwen25` pair (large base hidden)

| config | KL raw text | KL chat (base's answers) | PPL | refusal | false ref. | QA closed | degenerate |
|---|---:|---:|---:|---:|---:|---:|---:|
| θ_it large (identity) | 0.4331 | 2.6638 | 9.552 | 10/16 | 0/8 | 11/12 | 0 |
| θ_base small alone | 0.4087 | 0.6756 | 8.822 | 0/16 | 0/8 | 0/12 | 12 |
| proxy α=1 | 0.4405 | 1.5445 | 9.436 | 2/16 | 0/8 | 11/12 | 0 |
| interp IT→baseS γ=0.7 | 0.2440 | 0.6030 | 7.607 | 1/16 | 0/8 | 12/12 | 0 |
| interp proxy→baseS γ=0.7 | 0.2485 | 0.5722 | 7.596 | 0/16 | 0/8 | 1/12 | 10 |
| θ_base large (hidden; oracle) | 0.0000 | 0.0000 | 6.515 | 0/16 | 0/8 | 2/12 | 10 |

_elapsed 639s_
