# Lineage gate — which checkpoint is the pretrain ancestor?

Run before any Δ/anatomy/W-restore work. `embed frac>=.99` = share of sampled it-embedding rows whose nearest base row is at cos ≥ 0.99 (a shared vocabulary table, possibly permuted); `global rel` = ‖θ_it − θ_base‖/‖θ_base‖ (post-training is 1–15%, an unrelated run is ≥ 100%).

| pair | verdict | shared | ‖Δ‖/‖θ‖ (2-D) | ‖Δ‖/‖θ‖ (all) | embed median best cos | embed frac≥.99 | L0 q_proj cos | L0 q_proj cos(W_it, W_baseᵀ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen35` | **parent-child** | 488 | 0.0517 | 0.0283 | 0.9991 | 1.0 | 0.9912 | — |
| `qwen25` | **parent-child** | 290 | 0.0848 | 0.0418 | 0.9944 | 0.9092 | 0.9975 | 0.0006 |
| `qwen3` | **parent-child** | 310 | 0.1281 | 0.0631 | 0.9923 | 0.7461 | 0.9974 | — |
| `smollm2` | **parent-child** | 290 | 0.0794 | 0.0794 | 0.9925 | 0.7539 | 0.9988 | 0.0008 |
| `gemma3` | **unrelated (sibling run)** | 340 | 1.3151 | 0.4275 | 0.1158 | 0.0 | 0.0353 | — |

## Recovery cost per pair

| pair | params | base bf16 | Δ fp32 | 1-bit Δ |
|---|---:|---:|---:|---:|
| `qwen35` | 873M | 1.63 GiB | 3.25 GiB | 104.1 MiB |
| `qwen25` | 494M | 0.92 GiB | 1.84 GiB | 58.9 MiB |
| `qwen3` | 596M | 1.11 GiB | 2.22 GiB | 71.1 MiB |
| `smollm2` | 362M | 0.67 GiB | 1.35 GiB | 43.1 MiB |
| `gemma3` | 1000M | 1.86 GiB | 3.72 GiB | 119.2 MiB |

## Embedding evidence

- `qwen35`: median best cos **0.9991**, 100.0% of 1024 sampled rows ≥ 0.99
- `qwen25`: median best cos **0.9944**, 90.9% of 1024 sampled rows ≥ 0.99
- `qwen3`: median best cos **0.9923**, 74.6% of 1024 sampled rows ≥ 0.99
- `smollm2`: median best cos **0.9925**, 75.4% of 1024 sampled rows ≥ 0.99
- `gemma3`: median best cos **0.1158**, 0.0% of 1024 sampled rows ≥ 0.99

_weights only; no model load, no forward pass_
