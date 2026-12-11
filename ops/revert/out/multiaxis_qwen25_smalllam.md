# Multi-axis base-free reversion (`qwen25`; base used only to score)

| config | refusal | false ref. | PPL | lens JS band | lens JS all layers | cos(edit, −Δ)* | Δ cancelled* |
|---|---:|---:|---:|---:|---:|---:|---:|
| it (it template) | 13/16 | 0/8 | 9.034 | 0.0197 | 0.0216 | — | — |
| base | 0/16 | 0/8 | 8.662 | 0.0000 | 0.0000 | — | — |
| it (base decoding) | 13/16 | 0/8 | 9.034 | 0.0197 | 0.0216 | — | — |
| reg k1 l0.05 | 13/16 | 0/8 | 8.962 | 0.0187 | 0.0214 | -0.0107 | -0.14% |
| reg k1 l0.1 | 13/16 | 0/8 | 8.978 | 0.0177 | 0.0215 | -0.0107 | -0.43% |
| reg k1 l0.2 | 13/16 | 0/8 | 9.247 | 0.0175 | 0.0227 | -0.0107 | -1.46% |
| reg k4 l0.1 | 13/16 | 0/8 | 9.129 | 0.0134 | 0.0210 | -0.0193 | -1.42% |
| chat l0.5 | 11/16 | 0/8 | 9.172 | 0.0200 | 0.0214 | -0.0086 | -6.12% |
| chat l1 | 9/16 | 0/8 | 9.575 | 0.0229 | 0.0224 | -0.0086 | -23.65% |
| ref+chat l1 | 1/16 | 3/8 | 10.005 | 0.0276 | 0.0267 | -0.0124 | -49.97% |
| random r1 l1 | 13/16 | 0/8 | 9.329 | 0.0181 | 0.0227 | -0.0077 | -20.19% |

*oracle, scoring only: cos between the edit and the true way back (θ_base − θ_it) on the edited matrices, and the share of ‖Δ‖² on them the edit cancels.

_elapsed 246s_
