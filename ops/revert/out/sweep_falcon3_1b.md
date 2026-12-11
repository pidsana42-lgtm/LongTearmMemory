# Δ anatomy: `tiiuae/Falcon3-1B-Instruct` − `tiiuae/Falcon3-1B-Base`

- shared tensors: **165**, params: **1669.4M**
- global ‖Δ‖/‖θ_base‖: **4.00%**
- round-trip mismatch (worst tensor): **3183491** elements in `lm_head.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `lm_head` | 1 | 86.3% | 7.18% |
| `mlp/gate_proj` | 18 | 3.4% | 1.72% |
| `mlp/down_proj` | 18 | 3.2% | 1.82% |
| `mlp/up_proj` | 18 | 3.2% | 1.76% |
| `embed` | 1 | 1.5% | 1.54% |
| `attn/q_proj` | 18 | 0.9% | 1.82% |
| `attn/o_proj` | 18 | 0.7% | 1.72% |
| `attn/k_proj` | 18 | 0.4% | 1.70% |
| `attn/v_proj` | 18 | 0.3% | 1.66% |
| `norm` | 36 | 0.0% | 0.37% |
| `other` | 1 | 0.0% | 0.17% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 66.7% | 70.0% | 73.2% | 76.1% | 78.7% | 81.2% | 83.8% | 86.7% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `lm_head.weight` | global | 86.3% | 7.18% | 5.6 | 24.5% |
| `model.embed_tokens.weight` | global | 1.5% | 1.54% | 1455.0 | 49.3% |
| `model.layers.16.mlp.gate_proj.weight` | L16 | 0.2% | 1.99% | 843.4 | 54.7% |
| `model.layers.15.mlp.gate_proj.weight` | L15 | 0.2% | 1.92% | 840.3 | 54.6% |
| `model.layers.15.mlp.up_proj.weight` | L15 | 0.2% | 1.88% | 881.1 | 54.5% |
| `model.layers.16.mlp.up_proj.weight` | L16 | 0.2% | 1.93% | 917.3 | 54.3% |
| `model.layers.14.mlp.gate_proj.weight` | L14 | 0.2% | 1.91% | 981.8 | 54.5% |
| `model.layers.17.mlp.gate_proj.weight` | L17 | 0.2% | 1.86% | 902.9 | 54.3% |
| `model.layers.15.mlp.down_proj.weight` | L15 | 0.2% | 1.92% | 1280.0 | 54.3% |
| `model.layers.13.mlp.gate_proj.weight` | L13 | 0.2% | 1.83% | 1044.0 | 54.3% |
| `model.layers.12.mlp.gate_proj.weight` | L12 | 0.2% | 1.83% | 1017.0 | 54.3% |
| `model.layers.14.mlp.up_proj.weight` | L14 | 0.2% | 1.87% | 988.4 | 54.4% |
| `model.layers.16.mlp.down_proj.weight` | L16 | 0.2% | 2.01% | 1191.4 | 54.3% |
| `model.layers.14.mlp.down_proj.weight` | L14 | 0.2% | 1.91% | 1354.7 | 54.4% |
| `model.layers.11.mlp.gate_proj.weight` | L11 | 0.2% | 1.84% | 985.0 | 54.3% |
| `model.layers.13.mlp.up_proj.weight` | L13 | 0.2% | 1.76% | 1027.1 | 54.4% |
| `model.layers.13.mlp.down_proj.weight` | L13 | 0.2% | 1.83% | 1253.6 | 54.4% |
| `model.layers.17.mlp.up_proj.weight` | L17 | 0.2% | 1.85% | 971.6 | 54.2% |
| `model.layers.10.mlp.gate_proj.weight` | L10 | 0.2% | 1.75% | 965.5 | 54.4% |
| `model.layers.12.mlp.up_proj.weight` | L12 | 0.2% | 1.75% | 999.0 | 54.5% |
| `model.layers.12.mlp.down_proj.weight` | L12 | 0.2% | 1.81% | 1241.9 | 54.5% |
| `model.layers.9.mlp.gate_proj.weight` | L09 | 0.2% | 1.73% | 968.7 | 54.4% |
| `model.layers.11.mlp.down_proj.weight` | L11 | 0.2% | 1.83% | 1234.1 | 54.6% |
| `model.layers.11.mlp.up_proj.weight` | L11 | 0.2% | 1.78% | 957.5 | 54.6% |
| `model.layers.8.mlp.gate_proj.weight` | L08 | 0.2% | 1.75% | 951.9 | 54.6% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 0.7% |
| L01 | 0.6% |
| L02 | 0.6% |
| L03 | 0.6% |
| L04 | 0.6% |
| L05 | 0.6% |
| L06 | 0.6% |
| L07 | 0.6% |
| L08 | 0.7% |
| L09 | 0.7% |
| L10 | 0.7% |
| L11 | 0.7% |
| L12 | 0.7% |
| L13 | 0.7% |
| L14 | 0.8% |
| L15 | 0.8% |
| L16 | 0.8% |
| L17 | 0.7% |
| global | 87.9% |

_elapsed 153.8s_
