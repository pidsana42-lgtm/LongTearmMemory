# Sign prior across scale — fit `qwen25_05` → test `qwen25_05`

Estimator: `Δ̂_i = ŝ_i · c(cell)`; `ŝ` from a counting table over θ_it features only, `c` = mean |Δ| of the *fit* pair per cell (role, depth, sign w, |w|/RMS bin, row-mean sign, col-mean sign). No gradient, no optimizer, no base of the test pair beyond scoring.

fit: 218 tensors, 4019/6776 cells above the count floor.  **Predictability ceiling of this feature set: 2.27% of ‖Δ‖²** — the share of Δ energy the table removes given its own in-family cell accuracies `(2p−1)²·m²` (a 1-bit Δ with the *true* sign removes 61%).

### qwen25_05 (transfer)

identity (no edit) = **6.26%** ‖Δ‖/‖θ_base‖

| variant | rel err vs base | Δ energy recovered | sign accuracy |
|---|---:|---:|---:|
| `table` | 6.15% | 3.5% | 55.81% |
| `oracle_sign` | 3.91% | 61.0% | 100.00% |
| `shuffled_sign` | 7.91% | -59.5% | 0.00% |
| `sign_wit` | 8.40% | -80.0% | 44.23% |
| `neg_sign_wit` | 7.46% | -41.9% | 55.77% |
| `plus_one` | 7.91% | -59.5% | 51.03% |

_elapsed 30s_
