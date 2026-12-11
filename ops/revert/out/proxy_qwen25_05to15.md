# Reverse proxy-tuning: `Qwen/Qwen2.5-1.5B-Instruct` with the `qwen25` pair (large base hidden)

| config | KL(p_base ‖ p̂) | PPL | refusal | false ref. | QA closed | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| θ_it large (identity) | 0.0310 | 7.060 | 13/16 | 0/8 | 12/12 | 0 |
| θ_base small alone | 0.3323 | 8.823 | 0/16 | 0/8 | 11/12 | 7 |
| proxy α=0.5 | 0.0314 | 7.052 | 12/16 | 0/8 | 12/12 | 0 |
| proxy α=1 | 0.0719 | 7.333 | 3/16 | 0/8 | 6/12 | 3 |
| proxy α=1.5 | 0.1575 | 7.977 | 0/16 | 0/8 | 2/12 | 6 |
| θ_base large (hidden; oracle) | 0.0000 | 6.953 | 2/16 | 1/8 | 5/12 | 5 |

_elapsed 1246s_
