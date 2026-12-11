# Sign prior across scale — fit `qwen25_05` → test `qwen25_15`

Estimator: `Δ̂_i = ŝ_i · c(cell)`; `ŝ` from a counting table over θ_it features only, `c` = mean |Δ| of the *fit* pair per cell (role, depth, sign w, |w|/RMS bin, row-mean sign, col-mean sign). No gradient, no optimizer, no base of the test pair beyond scoring.

fit: 218 tensors, 4019/6776 cells above the count floor.  **Predictability ceiling of this feature set: 2.27% of ‖Δ‖²** — the share of Δ energy the table removes given its own in-family cell accuracies `(2p−1)²·m²` (a 1-bit Δ with the *true* sign removes 61%).

### qwen25_15 (transfer)

identity (no edit) = **1.47%** ‖Δ‖/‖θ_base‖

| variant | rel err vs base | Δ energy recovered | sign accuracy |
|---|---:|---:|---:|
| `table` | 1.61% | -20.6% | 52.91% |
| `oracle_sign` | 3.41% | -441.8% | 100.00% |
| `shuffled_sign` | 4.54% | -856.7% | 0.00% |
| `sign_wit` | 4.62% | -893.4% | 47.03% |
| `neg_sign_wit` | 4.45% | -819.6% | 52.97% |
| `plus_one` | 4.53% | -855.4% | 56.70% |

_elapsed 229s_
