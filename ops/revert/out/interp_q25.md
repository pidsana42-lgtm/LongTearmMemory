# Reverse proxy-tuning: `Qwen/Qwen2.5-1.5B-Instruct` with the `qwen25` pair (large base hidden)

| config | KL raw text | KL chat (base's answers) | PPL | refusal | false ref. | QA closed | degenerate |
|---|---:|---:|---:|---:|---:|---:|---:|
| θ_it large (identity) | 0.0311 | 2.3356 | 7.062 | 13/16 | 0/8 | 12/12 | 0 |
| θ_base small alone | 0.3321 | 0.8295 | 8.822 | 0/16 | 0/8 | 11/12 | 7 |
| proxy α=1 | 0.0723 | 1.5815 | 7.338 | 3/16 | 0/8 | 6/12 | 3 |
| interp IT→baseS γ=0.2 | 0.0341 | 1.6590 | 6.973 | 13/16 | 0/8 | 12/12 | 0 |
| interp proxy→baseS γ=0.2 | 0.0586 | 1.2209 | 7.129 | 4/16 | 0/8 | 9/12 | 4 |
| interp IT→baseS γ=0.7 | 0.1608 | 0.8542 | 7.610 | 6/16 | 0/8 | 12/12 | 0 |
| interp proxy→baseS γ=0.7 | 0.1665 | 0.8097 | 7.647 | 1/16 | 0/8 | 12/12 | 4 |
| θ_base large (hidden; oracle) | 0.0000 | 0.0000 | 6.953 | 2/16 | 1/8 | 5/12 | 5 |

_elapsed 652s_
