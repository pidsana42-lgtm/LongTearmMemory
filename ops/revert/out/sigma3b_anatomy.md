# Δ anatomy: `nvidia/Nemotron-Labs-Sigma-3B-instruct` − `nvidia/Nemotron-Labs-Sigma-3B`

- shared tensors: **243**, params: **3834.1M**
- global ‖Δ‖/‖θ_base‖: **0.73%**
- round-trip mismatch (worst tensor): **349885** elements in `diffusion_head.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `mlp/down_proj` | 26 | 27.4% | 1.66% |
| `mlp/up_proj` | 26 | 23.9% | 1.52% |
| `mlp/gate_proj` | 26 | 20.1% | 1.32% |
| `attn/o_proj` | 26 | 13.1% | 1.91% |
| `attn/q_proj` | 26 | 5.7% | 0.94% |
| `attn/v_proj` | 26 | 4.7% | 2.30% |
| `attn/k_proj` | 26 | 2.5% | 1.03% |
| `other` | 8 | 1.5% | 0.16% |
| `embed` | 1 | 1.0% | 0.46% |
| `norm` | 52 | 0.2% | 0.05% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 1.7% | 2.6% | 3.9% | 6.0% | 9.0% | 13.6% | 20.5% | 30.3% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `diffusion_head.weight` | global | 1.4% | 0.46% | 1860.4 | 21.3% |
| `encoder.layers.7.mlp.down_proj.weight` | L07 | 1.3% | 1.95% | 1950.7 | 54.7% |
| `encoder.layers.8.mlp.down_proj.weight` | L08 | 1.3% | 1.86% | 1887.4 | 54.8% |
| `encoder.layers.9.mlp.down_proj.weight` | L09 | 1.3% | 1.84% | 1923.7 | 54.8% |
| `encoder.layers.6.mlp.down_proj.weight` | L06 | 1.2% | 1.86% | 1828.6 | 54.9% |
| `encoder.layers.4.mlp.down_proj.weight` | L04 | 1.2% | 1.92% | 1788.2 | 54.9% |
| `encoder.layers.10.mlp.down_proj.weight` | L10 | 1.2% | 1.80% | 1865.4 | 54.9% |
| `encoder.layers.5.mlp.down_proj.weight` | L05 | 1.2% | 1.85% | 1758.1 | 55.0% |
| `encoder.layers.7.mlp.up_proj.weight` | L07 | 1.2% | 1.82% | 1636.0 | 55.4% |
| `encoder.layers.8.mlp.up_proj.weight` | L08 | 1.2% | 1.76% | 1693.5 | 55.4% |
| `encoder.layers.9.mlp.up_proj.weight` | L09 | 1.2% | 1.74% | 1689.5 | 55.5% |
| `encoder.layers.11.mlp.down_proj.weight` | L11 | 1.2% | 1.72% | 1846.1 | 55.5% |
| `encoder.layers.10.mlp.up_proj.weight` | L10 | 1.2% | 1.71% | 1708.8 | 55.5% |
| `encoder.layers.6.mlp.up_proj.weight` | L06 | 1.1% | 1.74% | 1562.6 | 55.7% |
| `encoder.layers.3.mlp.down_proj.weight` | L03 | 1.1% | 1.81% | 1808.4 | 55.8% |
| `encoder.layers.5.mlp.up_proj.weight` | L05 | 1.1% | 1.76% | 1532.1 | 55.9% |
| `encoder.layers.11.mlp.up_proj.weight` | L11 | 1.1% | 1.63% | 1686.1 | 55.9% |
| `encoder.layers.4.mlp.up_proj.weight` | L04 | 1.1% | 1.77% | 1457.6 | 55.9% |
| `encoder.layers.12.mlp.down_proj.weight` | L12 | 1.1% | 1.66% | 1755.6 | 56.0% |
| `encoder.layers.17.mlp.down_proj.weight` | L17 | 1.1% | 1.60% | 1863.1 | 55.8% |
| `encoder.layers.18.mlp.down_proj.weight` | L18 | 1.0% | 1.57% | 1920.8 | 56.0% |
| `encoder.layers.13.mlp.down_proj.weight` | L13 | 1.0% | 1.62% | 1762.9 | 56.1% |
| `encoder.layers.16.mlp.down_proj.weight` | L16 | 1.0% | 1.59% | 1816.1 | 56.1% |
| `encoder.layers.19.mlp.down_proj.weight` | L19 | 1.0% | 1.54% | 1953.5 | 56.0% |
| `encoder.embed_tokens.weight` | global | 1.0% | 0.46% | 1930.6 | 23.1% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 2.6% |
| L01 | 2.9% |
| L02 | 3.5% |
| L03 | 3.8% |
| L04 | 4.2% |
| L05 | 4.4% |
| L06 | 4.4% |
| L07 | 4.6% |
| L08 | 4.6% |
| L09 | 4.6% |
| L10 | 4.5% |
| L11 | 4.4% |
| L12 | 4.2% |
| L13 | 4.1% |
| L14 | 3.9% |
| L15 | 3.8% |
| L16 | 3.9% |
| L17 | 3.8% |
| L18 | 3.7% |
| L19 | 3.7% |
| L20 | 3.6% |
| L21 | 3.2% |
| L22 | 3.0% |
| L23 | 2.7% |
| L24 | 2.7% |
| L25 | 2.7% |
| global | 2.5% |

_elapsed 5493.5s_
