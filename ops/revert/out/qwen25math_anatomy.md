# Δ anatomy: `Qwen/Qwen2.5-Math-1.5B` − `Qwen/Qwen2.5-1.5B`

- shared tensors: **338**, params: **1543.7M**
- global ‖Δ‖/‖θ_base‖: **108.03%**
- round-trip mismatch (worst tensor): **72367344** elements in `model.embed_tokens.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `mlp/gate_proj` | 28 | 25.3% | 154.40% |
| `mlp/up_proj` | 28 | 24.5% | 158.88% |
| `mlp/down_proj` | 28 | 22.5% | 157.42% |
| `embed` | 1 | 9.0% | 133.12% |
| `attn/k_proj` | 56 | 7.6% | 43.57% |
| `attn/q_proj` | 56 | 6.5% | 109.49% |
| `attn/o_proj` | 28 | 3.4% | 149.50% |
| `attn/v_proj` | 56 | 0.6% | 139.37% |
| `norm` | 56 | 0.3% | 32.92% |
| `other` | 1 | 0.1% | 33.31% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 3.0% | 3.3% | 3.9% | 4.8% | 6.4% | 9.3% | 14.3% | 23.0% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.embed_tokens.weight` | global | 9.0% | 133.12% | 403.8 | 52.8% |
| `model.layers.0.self_attn.k_proj.bias` | L00 | 6.6% | 41.42% | 0.0 | 10.2% |
| `model.layers.0.self_attn.q_proj.bias` | L00 | 1.8% | 228.41% | 0.0 | 8.5% |
| `model.layers.3.mlp.gate_proj.weight` | L03 | 1.2% | 152.29% | 1309.8 | 54.6% |
| `model.layers.4.mlp.gate_proj.weight` | L04 | 1.2% | 157.91% | 1325.9 | 54.3% |
| `model.layers.2.mlp.gate_proj.weight` | L02 | 1.1% | 151.37% | 1262.8 | 54.8% |
| `model.layers.1.mlp.gate_proj.weight` | L01 | 1.1% | 155.18% | 1210.4 | 54.6% |
| `model.layers.5.mlp.gate_proj.weight` | L05 | 1.1% | 150.56% | 1319.2 | 54.7% |
| `model.layers.26.mlp.up_proj.weight` | L26 | 1.1% | 159.50% | 1341.6 | 54.3% |
| `model.layers.25.mlp.up_proj.weight` | L25 | 1.0% | 159.89% | 1357.0 | 54.6% |
| `model.layers.6.mlp.gate_proj.weight` | L06 | 1.0% | 158.90% | 1320.3 | 54.5% |
| `model.layers.24.mlp.up_proj.weight` | L24 | 1.0% | 159.77% | 1357.3 | 54.6% |
| `model.layers.0.mlp.gate_proj.weight` | L00 | 1.0% | 154.20% | 1038.8 | 54.2% |
| `model.layers.23.mlp.up_proj.weight` | L23 | 1.0% | 158.51% | 1352.1 | 54.4% |
| `model.layers.26.mlp.down_proj.weight` | L26 | 1.0% | 159.94% | 1346.2 | 54.2% |
| `model.layers.7.mlp.gate_proj.weight` | L07 | 1.0% | 159.00% | 1309.1 | 54.2% |
| `model.layers.25.mlp.down_proj.weight` | L25 | 1.0% | 157.27% | 1322.4 | 54.0% |
| `model.layers.1.mlp.up_proj.weight` | L01 | 1.0% | 161.75% | 1234.2 | 53.6% |
| `model.layers.27.mlp.up_proj.weight` | L27 | 0.9% | 163.32% | 1308.7 | 54.0% |
| `model.layers.8.mlp.gate_proj.weight` | L08 | 0.9% | 158.23% | 1321.7 | 54.5% |
| `model.layers.22.mlp.up_proj.weight` | L22 | 0.9% | 157.04% | 1352.5 | 54.0% |
| `model.layers.24.mlp.down_proj.weight` | L24 | 0.9% | 157.04% | 1327.6 | 53.9% |
| `model.layers.21.mlp.up_proj.weight` | L21 | 0.9% | 155.87% | 1346.0 | 54.1% |
| `model.layers.20.mlp.up_proj.weight` | L20 | 0.9% | 156.71% | 1338.9 | 54.3% |
| `model.layers.9.mlp.gate_proj.weight` | L09 | 0.9% | 158.89% | 1327.4 | 54.5% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 11.5% |
| L01 | 3.4% |
| L02 | 3.2% |
| L03 | 3.2% |
| L04 | 3.1% |
| L05 | 3.1% |
| L06 | 3.1% |
| L07 | 3.0% |
| L08 | 2.9% |
| L09 | 2.9% |
| L10 | 2.8% |
| L11 | 2.8% |
| L12 | 2.7% |
| L13 | 2.7% |
| L14 | 2.6% |
| L15 | 3.1% |
| L16 | 2.6% |
| L17 | 2.6% |
| L18 | 2.6% |
| L19 | 2.6% |
| L20 | 2.8% |
| L21 | 2.9% |
| L22 | 2.9% |
| L23 | 3.1% |
| L24 | 3.2% |
| L25 | 3.2% |
| L26 | 3.3% |
| L27 | 3.0% |
| global | 9.1% |

_elapsed 173.0s_
