# Lineage gate — which checkpoint is the pretrain ancestor?

Run before any Δ/anatomy/W-restore work. `embed frac>=.99` = share of sampled it-embedding rows whose nearest base row is at cos ≥ 0.99 (a shared vocabulary table, possibly permuted); `global rel` = ‖θ_it − θ_base‖/‖θ_base‖ (post-training is 1–15%, an unrelated run is ≥ 100%).

| pair | verdict | shared | ‖Δ‖/‖θ‖ (2-D) | ‖Δ‖/‖θ‖ (all) | embed median best cos | embed frac≥.99 | L0 q_proj cos | L0 q_proj cos(W_it, W_baseᵀ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen25math` | **unrelated (sibling run)** | 338 | 1.5292 | 1.0803 | 0.0784 | 0.0 | 0.1001 | -0.0004 |
| `r1distill` | **parent-child** | 338 | 0.174 | 0.1194 | 0.9944 | 0.7773 | 0.9951 | 0.0013 |

## Recovery cost per pair

| pair | params | base bf16 | Δ fp32 | 1-bit Δ |
|---|---:|---:|---:|---:|
| `qwen25math` | 1544M | 2.88 GiB | 5.75 GiB | 184.0 MiB |
| `r1distill` | 1544M | 2.88 GiB | 5.75 GiB | 184.0 MiB |

## Embedding evidence

- `qwen25math`: median best cos **0.0784**, 0.0% of 1024 sampled rows ≥ 0.99
- `r1distill`: median best cos **0.9944**, 77.7% of 1024 sampled rows ≥ 0.99

_weights only; no model load, no forward pass_
