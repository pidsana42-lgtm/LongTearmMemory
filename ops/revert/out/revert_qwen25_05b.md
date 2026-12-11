# Reversal estimators: `Qwen/Qwen2.5-0.5B-Instruct` → θ̂ vs `Qwen/Qwen2.5-0.5B`

- tensors scored: **169**
- layers: `all`

`identity` = no surgery. A method only earns its place by beating it.

| estimator | family | rel err vs base | Δ cancelled | cos(θ̂,θ_base) | tensors |
|---|---|---:|---:|---:|---:|
| `delta_bf16` | side-info | 0.01% | 100.0% | 1.000000 | 168 |
| `bitdelta_2bit` | side-info | 2.04% | 93.1% | 0.999793 | 168 |
| `bitdelta_1bit` | side-info | 4.76% | 61.0% | 0.998882 | 168 |
| `oracle_dr64` | oracle | 6.97% | 19.2% | 0.997641 | 168 |
| `oracle_dr16` | oracle | 7.49% | 6.7% | 0.997287 | 168 |
| `rownorm_from_base` | side-info | 7.59% | 4.8% | 0.997117 | 168 |
| `colnorm_from_base` | side-info | 7.61% | 4.5% | 0.997104 | 168 |
| `spec_from_base` | side-info | 7.61% | 4.4% | 0.997103 | 168 |
| `oracle_dr4` | oracle | 7.65% | 2.6% | 0.997168 | 168 |
| `oracle_dr1` | oracle | 7.72% | 0.9% | 0.997123 | 168 |
| `identity` | base-free | 8.48% | 0.0% | 0.996513 | 169 |
| `row_outlier` | base-free | 11.16% | 0.0% | 0.993906 | 1 |
| `gap` | base-free | 17.88% | -6.5% | 0.983997 | 168 |
| `mp_x5` | base-free | 25.93% | -14.0% | 0.965894 | 168 |
| `mp_x3` | base-free | 34.24% | -26.6% | 0.939654 | 168 |
| `mp_x2` | base-free | 41.03% | -39.0% | 0.912063 | 168 |

`base-free` = can be applied with no side file. `side-info` = needs a compact summary of the base (1 bit/weight, or one spectrum/norm per tensor). `oracle` = reads the true Δ, ceiling only.

_elapsed 141.8s_
