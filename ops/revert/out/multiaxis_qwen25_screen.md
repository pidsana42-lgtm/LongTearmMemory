# Multi-axis base-free reversion (`qwen25`; base used only to score)

| config | refusal | false ref. | PPL | lens JS band | lens JS all layers | cos(edit, −Δ)* | Δ cancelled* |
|---|---:|---:|---:|---:|---:|---:|---:|
| it (it template) | 13/16 | 0/8 | 9.034 | 0.0197 | 0.0216 | — | — |
| base | 0/16 | 0/8 | 8.662 | 0.0000 | 0.0000 | — | — |
| it (base decoding) | 13/16 | 0/8 | 9.034 | 0.0197 | 0.0216 | — | — |
| refusal | 6/16 | 2/8 | 9.177 | 0.0219 | 0.0229 | -0.0089 | -6.81% |
| refusal+chat | 3/16 | 2/8 | 9.298 | 0.0209 | 0.0223 | -0.0124 | -12.92% |
| register k1 | 0/16 | 0/8 | 225.064 | 0.5245 | 0.3588 | -0.0107 | -31.81% |
| register k4 | 0/16 | 0/8 | 1008.879 | 0.6007 | 0.4471 | -0.0193 | -106.91% |
| register k8 | 1/16 | 0/8 | 2171.117 | 0.6156 | 0.4539 | -0.0261 | -196.41% |
| all: ref+chat+reg k4 | 5/16 | 3/8 | 11.903 | 0.0392 | 0.0508 | -0.0228 | -40.35% |
| all: ref+chat+reg k4 λ1 | 0/16 | 0/8 | 1521.244 | 0.6123 | 0.4532 | -0.0228 | -155.83% |
| all: ref+chat+reg k8 | 6/16 | 3/8 | 13.172 | 0.0670 | 0.0639 | -0.0287 | -63.47% |
| control: random r6 | 11/16 | 0/8 | 10.263 | 0.0326 | 0.0364 | -0.0187 | -122.31% |

*oracle, scoring only: cos between the edit and the true way back (θ_base − θ_it) on the edited matrices, and the share of ‖Δ‖² on them the edit cancels.

_elapsed 216s_
