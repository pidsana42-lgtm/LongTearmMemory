# Δ anatomy: `Qwen/Qwen3-4B` − `Qwen/Qwen3-4B-Base`

- shared tensors: **398**, params: **4022.5M**
- global ‖Δ‖/‖θ_base‖: **9.49%**
- round-trip mismatch (worst tensor): **14838747** elements in `model.embed_tokens.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `mlp/gate_proj` | 36 | 27.0% | 10.63% |
| `mlp/up_proj` | 36 | 20.3% | 9.86% |
| `mlp/down_proj` | 36 | 19.8% | 9.95% |
| `embed` | 1 | 11.2% | 11.51% |
| `attn/q_proj` | 36 | 10.5% | 10.96% |
| `attn/o_proj` | 36 | 7.1% | 9.22% |
| `attn/k_proj` | 36 | 2.3% | 10.90% |
| `attn/v_proj` | 36 | 1.8% | 8.40% |
| `norm` | 72 | 0.0% | 0.15% |
| `other` | 1 | 0.0% | 0.43% |
| `attn/q_norm` | 36 | 0.0% | 0.25% |
| `attn/k_norm` | 36 | 0.0% | 0.19% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 1.6% | 2.2% | 3.2% | 4.6% | 6.9% | 10.4% | 15.9% | 24.6% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.embed_tokens.weight` | global | 11.2% | 11.51% | 886.9 | 51.4% |
| `model.layers.20.mlp.gate_proj.weight` | L20 | 1.0% | 13.25% | 1699.3 | 54.4% |
| `model.layers.21.mlp.gate_proj.weight` | L21 | 1.0% | 13.41% | 1707.8 | 54.3% |
| `model.layers.23.mlp.gate_proj.weight` | L23 | 1.0% | 12.49% | 1677.8 | 54.4% |
| `model.layers.22.mlp.gate_proj.weight` | L22 | 1.0% | 12.91% | 1685.9 | 54.3% |
| `model.layers.24.mlp.gate_proj.weight` | L24 | 1.0% | 12.24% | 1669.8 | 54.4% |
| `model.layers.26.mlp.gate_proj.weight` | L26 | 1.0% | 12.05% | 1719.7 | 54.5% |
| `model.layers.25.mlp.gate_proj.weight` | L25 | 1.0% | 12.06% | 1688.7 | 54.5% |
| `model.layers.19.mlp.gate_proj.weight` | L19 | 1.0% | 12.95% | 1674.7 | 54.3% |
| `model.layers.18.mlp.gate_proj.weight` | L18 | 1.0% | 12.80% | 1683.5 | 54.3% |
| `model.layers.27.mlp.gate_proj.weight` | L27 | 1.0% | 11.96% | 1730.7 | 54.5% |
| `model.layers.28.mlp.gate_proj.weight` | L28 | 0.9% | 11.96% | 1747.4 | 54.5% |
| `model.layers.33.mlp.gate_proj.weight` | L33 | 0.9% | 12.45% | 1806.0 | 54.7% |
| `model.layers.17.mlp.gate_proj.weight` | L17 | 0.9% | 12.31% | 1683.6 | 54.5% |
| `model.layers.32.mlp.gate_proj.weight` | L32 | 0.9% | 12.19% | 1798.0 | 54.8% |
| `model.layers.16.mlp.gate_proj.weight` | L16 | 0.9% | 12.13% | 1731.4 | 54.6% |
| `model.layers.29.mlp.gate_proj.weight` | L29 | 0.9% | 11.71% | 1796.0 | 54.7% |
| `model.layers.34.mlp.gate_proj.weight` | L34 | 0.9% | 11.92% | 1766.0 | 54.4% |
| `model.layers.30.mlp.gate_proj.weight` | L30 | 0.9% | 11.66% | 1796.4 | 54.7% |
| `model.layers.31.mlp.gate_proj.weight` | L31 | 0.9% | 11.69% | 1813.7 | 54.8% |
| `model.layers.15.mlp.gate_proj.weight` | L15 | 0.9% | 12.08% | 1732.3 | 54.6% |
| `model.layers.14.mlp.gate_proj.weight` | L14 | 0.8% | 11.46% | 1744.4 | 54.6% |
| `model.layers.35.mlp.gate_proj.weight` | L35 | 0.8% | 10.51% | 1706.0 | 54.0% |
| `model.layers.13.mlp.gate_proj.weight` | L13 | 0.8% | 10.84% | 1742.3 | 54.7% |
| `model.layers.20.mlp.up_proj.weight` | L20 | 0.7% | 11.29% | 1722.4 | 53.4% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 1.4% |
| L01 | 0.9% |
| L02 | 0.9% |
| L03 | 1.1% |
| L04 | 1.5% |
| L05 | 1.5% |
| L06 | 1.7% |
| L07 | 1.8% |
| L08 | 1.9% |
| L09 | 2.0% |
| L10 | 2.0% |
| L11 | 2.2% |
| L12 | 2.3% |
| L13 | 2.5% |
| L14 | 2.6% |
| L15 | 2.7% |
| L16 | 2.8% |
| L17 | 2.8% |
| L18 | 3.0% |
| L19 | 3.1% |
| L20 | 3.2% |
| L21 | 3.1% |
| L22 | 3.0% |
| L23 | 3.0% |
| L24 | 3.0% |
| L25 | 3.0% |
| L26 | 3.2% |
| L27 | 3.1% |
| L28 | 3.1% |
| L29 | 3.1% |
| L30 | 3.0% |
| L31 | 3.0% |
| L32 | 3.1% |
| L33 | 3.1% |
| L34 | 2.8% |
| L35 | 2.4% |
| global | 11.2% |

_elapsed 346.5s_
