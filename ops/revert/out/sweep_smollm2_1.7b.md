# Δ anatomy: `HuggingFaceTB/SmolLM2-1.7B-Instruct` − `HuggingFaceTB/SmolLM2-1.7B`

- shared tensors: **218**, params: **1711.4M**
- global ‖Δ‖/‖θ_base‖: **6.34%**
- round-trip mismatch (worst tensor): **3312204** elements in `model.embed_tokens.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `mlp/gate_proj` | 24 | 28.3% | 7.09% |
| `mlp/up_proj` | 24 | 23.8% | 6.18% |
| `mlp/down_proj` | 24 | 22.1% | 6.04% |
| `attn/k_proj` | 24 | 6.2% | 5.98% |
| `attn/q_proj` | 24 | 6.2% | 5.91% |
| `embed` | 1 | 5.4% | 9.59% |
| `attn/o_proj` | 24 | 4.0% | 5.47% |
| `attn/v_proj` | 24 | 3.9% | 5.08% |
| `norm` | 48 | 0.0% | 1.35% |
| `other` | 1 | 0.0% | 0.24% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 0.7% | 1.2% | 2.1% | 3.5% | 5.9% | 9.7% | 16.1% | 26.1% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.embed_tokens.weight` | global | 5.4% | 9.59% | 1592.2 | 53.9% |
| `model.layers.21.mlp.gate_proj.weight` | L21 | 1.5% | 8.22% | 1419.3 | 54.7% |
| `model.layers.20.mlp.gate_proj.weight` | L20 | 1.5% | 8.18% | 1419.4 | 54.8% |
| `model.layers.16.mlp.gate_proj.weight` | L16 | 1.5% | 8.04% | 1362.6 | 54.6% |
| `model.layers.18.mlp.gate_proj.weight` | L18 | 1.4% | 8.01% | 1397.0 | 54.6% |
| `model.layers.19.mlp.gate_proj.weight` | L19 | 1.4% | 8.08% | 1407.9 | 54.7% |
| `model.layers.22.mlp.gate_proj.weight` | L22 | 1.4% | 8.00% | 1425.3 | 54.6% |
| `model.layers.17.mlp.gate_proj.weight` | L17 | 1.4% | 7.91% | 1372.9 | 54.6% |
| `model.layers.15.mlp.gate_proj.weight` | L15 | 1.4% | 7.89% | 1337.3 | 54.5% |
| `model.layers.13.mlp.gate_proj.weight` | L13 | 1.4% | 7.70% | 1345.0 | 54.4% |
| `model.layers.14.mlp.gate_proj.weight` | L14 | 1.4% | 7.70% | 1344.3 | 54.4% |
| `model.layers.12.mlp.gate_proj.weight` | L12 | 1.3% | 7.57% | 1344.4 | 54.5% |
| `model.layers.21.mlp.up_proj.weight` | L21 | 1.3% | 6.72% | 1443.4 | 54.6% |
| `model.layers.20.mlp.up_proj.weight` | L20 | 1.3% | 6.75% | 1442.1 | 54.6% |
| `model.layers.19.mlp.up_proj.weight` | L19 | 1.3% | 6.73% | 1429.2 | 54.5% |
| `model.layers.11.mlp.gate_proj.weight` | L11 | 1.3% | 7.37% | 1363.1 | 54.4% |
| `model.layers.18.mlp.up_proj.weight` | L18 | 1.2% | 6.71% | 1414.3 | 54.2% |
| `model.layers.16.mlp.up_proj.weight` | L16 | 1.2% | 6.75% | 1375.1 | 54.2% |
| `model.layers.10.mlp.gate_proj.weight` | L10 | 1.2% | 7.33% | 1390.6 | 54.5% |
| `model.layers.17.mlp.up_proj.weight` | L17 | 1.2% | 6.71% | 1387.3 | 54.1% |
| `model.layers.23.mlp.gate_proj.weight` | L23 | 1.2% | 7.22% | 1400.5 | 53.9% |
| `model.layers.22.mlp.up_proj.weight` | L22 | 1.2% | 6.47% | 1448.3 | 54.3% |
| `model.layers.15.mlp.up_proj.weight` | L15 | 1.2% | 6.68% | 1349.6 | 54.0% |
| `model.layers.9.mlp.gate_proj.weight` | L09 | 1.2% | 7.19% | 1432.1 | 54.7% |
| `model.layers.21.mlp.down_proj.weight` | L21 | 1.2% | 6.44% | 1542.5 | 54.6% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 1.8% |
| L01 | 2.2% |
| L02 | 2.6% |
| L03 | 2.9% |
| L04 | 3.3% |
| L05 | 3.4% |
| L06 | 3.6% |
| L07 | 3.6% |
| L08 | 3.8% |
| L09 | 3.8% |
| L10 | 3.9% |
| L11 | 4.0% |
| L12 | 4.2% |
| L13 | 4.4% |
| L14 | 4.4% |
| L15 | 4.7% |
| L16 | 4.9% |
| L17 | 4.8% |
| L18 | 4.9% |
| L19 | 4.9% |
| L20 | 4.9% |
| L21 | 4.9% |
| L22 | 4.7% |
| L23 | 3.9% |
| global | 5.4% |

_elapsed 165.2s_
