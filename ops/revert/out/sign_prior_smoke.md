# Sign prior across scale — fit `qwen25_05` → test `qwen25_05`

Estimator: `Δ̂_i = ŝ_i · c(cell)`; `ŝ` from a counting table over θ_it features only, `c` = mean |Δ| of the *fit* pair per cell (role, depth, sign w, |w|/RMS bin, row-mean sign, col-mean sign). No gradient, no optimizer, no base of the test pair beyond scoring.

fit: 2 tensors, 58/6776 cells above the count floor

### qwen25_05 (transfer)

identity (no edit) = **11.15%** ‖Δ‖/‖θ_base‖

| variant | rel err vs base | Δ energy recovered | sign accuracy |
|---|---:|---:|---:|
| `table` | 13.27% | -41.4% | 55.05% |
| `oracle_sign` | 7.03% | 60.3% | 100.00% |
| `shuffled_sign` | 14.12% | -60.2% | 0.00% |
| `sign_wit` | 14.91% | -78.7% | 44.98% |
| `plus_one` | 14.14% | -60.6% | 50.81% |

_elapsed 13s_
