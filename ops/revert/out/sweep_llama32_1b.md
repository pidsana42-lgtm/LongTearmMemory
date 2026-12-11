# Δ anatomy: `unsloth/Llama-3.2-1B-Instruct` − `unsloth/Llama-3.2-1B`

- shared tensors: **146**, params: **1235.8M**
- global ‖Δ‖/‖θ_base‖: **16.45%**
- round-trip mismatch (worst tensor): **17430765** elements in `model.embed_tokens.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `embed` | 1 | 33.5% | 19.46% |
| `mlp/gate_proj` | 16 | 23.4% | 16.20% |
| `mlp/up_proj` | 16 | 16.7% | 17.21% |
| `mlp/down_proj` | 16 | 16.0% | 17.27% |
| `attn/q_proj` | 16 | 5.4% | 12.21% |
| `attn/o_proj` | 16 | 3.1% | 16.64% |
| `attn/k_proj` | 16 | 1.4% | 9.19% |
| `attn/v_proj` | 16 | 0.6% | 15.53% |
| `norm` | 32 | 0.0% | 2.39% |
| `other` | 1 | 0.0% | 0.70% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 7.1% | 8.1% | 9.5% | 11.4% | 14.1% | 18.1% | 23.7% | 32.0% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.embed_tokens.weight` | global | 33.5% | 19.46% | 420.3 | 53.8% |
| `model.layers.8.mlp.gate_proj.weight` | L08 | 1.7% | 18.43% | 1505.4 | 54.0% |
| `model.layers.9.mlp.gate_proj.weight` | L09 | 1.7% | 17.57% | 1514.5 | 54.1% |
| `model.layers.7.mlp.gate_proj.weight` | L07 | 1.7% | 17.92% | 1468.1 | 54.0% |
| `model.layers.14.mlp.gate_proj.weight` | L14 | 1.7% | 17.00% | 1601.5 | 54.7% |
| `model.layers.10.mlp.gate_proj.weight` | L10 | 1.7% | 17.34% | 1553.0 | 54.4% |
| `model.layers.11.mlp.gate_proj.weight` | L11 | 1.6% | 17.03% | 1572.6 | 54.6% |
| `model.layers.6.mlp.gate_proj.weight` | L06 | 1.6% | 17.18% | 1481.5 | 54.2% |
| `model.layers.13.mlp.gate_proj.weight` | L13 | 1.6% | 17.43% | 1597.1 | 54.7% |
| `model.layers.12.mlp.gate_proj.weight` | L12 | 1.6% | 16.97% | 1584.5 | 54.7% |
| `model.layers.15.mlp.gate_proj.weight` | L15 | 1.5% | 15.46% | 1583.5 | 54.5% |
| `model.layers.5.mlp.gate_proj.weight` | L05 | 1.5% | 16.03% | 1507.1 | 54.3% |
| `model.layers.14.mlp.up_proj.weight` | L14 | 1.4% | 18.84% | 1613.4 | 54.2% |
| `model.layers.13.mlp.up_proj.weight` | L13 | 1.4% | 18.69% | 1607.0 | 54.5% |
| `model.layers.4.mlp.gate_proj.weight` | L04 | 1.4% | 14.57% | 1536.2 | 54.4% |
| `model.layers.12.mlp.up_proj.weight` | L12 | 1.4% | 18.90% | 1596.3 | 54.3% |
| `model.layers.15.mlp.up_proj.weight` | L15 | 1.3% | 16.67% | 1575.6 | 53.9% |
| `model.layers.12.mlp.down_proj.weight` | L12 | 1.3% | 18.75% | 1700.3 | 54.6% |
| `model.layers.13.mlp.down_proj.weight` | L13 | 1.3% | 18.30% | 1690.2 | 54.6% |
| `model.layers.14.mlp.down_proj.weight` | L14 | 1.3% | 18.59% | 1656.5 | 54.3% |
| `model.layers.3.mlp.gate_proj.weight` | L03 | 1.3% | 14.27% | 1557.3 | 54.6% |
| `model.layers.11.mlp.up_proj.weight` | L11 | 1.2% | 17.98% | 1587.7 | 53.9% |
| `model.layers.11.mlp.down_proj.weight` | L11 | 1.1% | 17.85% | 1694.3 | 54.4% |
| `model.layers.10.mlp.up_proj.weight` | L10 | 1.1% | 17.68% | 1571.2 | 53.5% |
| `model.layers.2.mlp.gate_proj.weight` | L02 | 1.1% | 14.38% | 1631.8 | 54.8% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 2.7% |
| L01 | 2.9% |
| L02 | 3.3% |
| L03 | 3.5% |
| L04 | 3.6% |
| L05 | 3.8% |
| L06 | 4.1% |
| L07 | 4.3% |
| L08 | 4.4% |
| L09 | 4.4% |
| L10 | 4.5% |
| L11 | 4.8% |
| L12 | 5.1% |
| L13 | 5.2% |
| L14 | 5.2% |
| L15 | 4.7% |
| global | 33.5% |

_elapsed 92.3s_
