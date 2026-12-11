# Lineage gate — which checkpoint is the pretrain ancestor?

Run before any Δ/anatomy/W-restore work. `embed frac>=.99` = share of sampled it-embedding rows whose nearest base row is at cos ≥ 0.99 (a shared vocabulary table, possibly permuted); `global rel` = ‖θ_it − θ_base‖/‖θ_base‖ (post-training is 1–15%, an unrelated run is ≥ 100%).

| pair | verdict | shared | ‖Δ‖/‖θ‖ (2-D) | ‖Δ‖/‖θ‖ (all) | embed median best cos | embed frac≥.99 | L0 q_proj cos | L0 q_proj cos(W_it, W_baseᵀ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sigma3b` | **error: SafetensorError** | 0 | — | — | — | — | — | — |

## Recovery cost per pair

| pair | params | base bf16 | Δ fp32 | 1-bit Δ |
|---|---:|---:|---:|---:|

## Embedding evidence


_weights only; no model load, no forward pass_
