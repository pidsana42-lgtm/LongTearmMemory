# Reversal estimators: `Qwen/Qwen3.5-0.8B` → θ̂ vs `ops/revert/tmp/base_dir`

- tensors scored: **246**
- layers: `all`

`identity` = no surgery. A method only earns its place by beating it.

| estimator | rel err vs base | Δ cancelled | cos(θ̂,θ_base) | tensors |
|---|---:|---:|---:|---:|
| `row_outlier` | 4.46% | 0.0% | 0.999021 | 1 |
| `oracle_dr64` | 4.93% | 24.0% | 0.998786 | 245 |
| `identity` | 5.23% | 0.0% | 0.998636 | 246 |
| `oracle_dr16` | 5.40% | 8.8% | 0.998543 | 245 |
| `oracle_dr4` | 5.56% | 3.2% | 0.998453 | 245 |
| `oracle_dr1` | 5.62% | 1.2% | 0.998421 | 245 |
| `gap` | 42.92% | -12.9% | 0.903193 | 245 |
| `mp_x5` | 51.26% | -17.8% | 0.858637 | 245 |
| `mp_x3` | 55.91% | -18.7% | 0.829080 | 245 |
| `mp_x2` | 65.09% | -18.9% | 0.759138 | 245 |

_elapsed 242.9s_
