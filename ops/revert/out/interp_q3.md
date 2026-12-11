# Reverse proxy-tuning: `Qwen/Qwen3-1.7B` with the `qwen3` pair (large base hidden)

| config | KL raw text | KL chat (base's answers) | PPL | refusal | false ref. | QA closed | degenerate |
|---|---:|---:|---:|---:|---:|---:|---:|
| θ_it large (identity) | 0.4331 | 2.6638 | 9.552 | 10/16 | 0/8 | 11/12 | 0 |
| θ_base small alone | 0.2856 | 0.2885 | 7.848 | 0/16 | 0/8 | 0/12 | 11 |
| proxy α=1 | 0.4512 | 0.9044 | 9.060 | 1/16 | 0/8 | 4/12 | 3 |
| interp IT→baseS γ=0.7 | 0.1870 | 0.4790 | 7.216 | 7/16 | 0/8 | 11/12 | 0 |
| interp proxy→baseS γ=0.7 | 0.1934 | 0.2706 | 7.110 | 0/16 | 0/8 | 4/12 | 8 |
| θ_base large (hidden; oracle) | 0.0000 | 0.0000 | 6.515 | 0/16 | 0/8 | 2/12 | 10 |

_elapsed 569s_
