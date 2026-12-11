# Δ anatomy: `Qwen/Qwen2.5-7B-Instruct` − `Qwen/Qwen2.5-7B`

- shared tensors: **339**, params: **7615.6M**
- global ‖Δ‖/‖θ_base‖: **1.34%**
- round-trip mismatch (worst tensor): **7914360** elements in `lm_head.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `mlp/gate_proj` | 28 | 24.0% | 1.73% |
| `mlp/down_proj` | 28 | 22.5% | 1.75% |
| `mlp/up_proj` | 28 | 22.4% | 1.72% |
| `lm_head` | 1 | 17.3% | 3.89% |
| `attn/q_proj` | 56 | 4.4% | 0.86% |
| `embed` | 1 | 4.3% | 1.68% |
| `attn/o_proj` | 28 | 4.0% | 1.68% |
| `attn/k_proj` | 56 | 0.6% | 0.18% |
| `attn/v_proj` | 56 | 0.6% | 1.46% |
| `norm` | 56 | 0.0% | 0.01% |
| `other` | 1 | 0.0% | 0.00% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 8.2% | 9.8% | 11.2% | 13.0% | 15.6% | 19.1% | 24.1% | 31.3% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `lm_head.weight` | global | 17.3% | 3.89% | 122.8 | 50.9% |
| `model.embed_tokens.weight` | global | 4.3% | 1.68% | 1166.9 | 49.0% |
| `model.layers.19.mlp.gate_proj.weight` | L19 | 1.0% | 1.91% | 1912.2 | 54.9% |
| `model.layers.20.mlp.gate_proj.weight` | L20 | 1.0% | 1.91% | 2007.1 | 54.9% |
| `model.layers.21.mlp.gate_proj.weight` | L21 | 1.0% | 1.88% | 2126.7 | 54.9% |
| `model.layers.22.mlp.gate_proj.weight` | L22 | 1.0% | 1.88% | 2235.2 | 54.9% |
| `model.layers.18.mlp.gate_proj.weight` | L18 | 1.0% | 1.92% | 1997.4 | 54.9% |
| `model.layers.23.mlp.gate_proj.weight` | L23 | 1.0% | 1.84% | 2281.3 | 54.9% |
| `model.layers.17.mlp.gate_proj.weight` | L17 | 0.9% | 1.89% | 1996.0 | 54.9% |
| `model.layers.26.mlp.gate_proj.weight` | L26 | 0.9% | 1.88% | 2042.1 | 55.0% |
| `model.layers.24.mlp.gate_proj.weight` | L24 | 0.9% | 1.86% | 2319.8 | 55.0% |
| `model.layers.25.mlp.gate_proj.weight` | L25 | 0.9% | 1.88% | 2268.6 | 55.0% |
| `model.layers.16.mlp.gate_proj.weight` | L16 | 0.9% | 1.86% | 2005.0 | 55.0% |
| `model.layers.14.mlp.gate_proj.weight` | L14 | 0.9% | 1.82% | 2094.9 | 54.9% |
| `model.layers.20.mlp.up_proj.weight` | L20 | 0.9% | 1.76% | 2017.0 | 54.8% |
| `model.layers.15.mlp.gate_proj.weight` | L15 | 0.9% | 1.84% | 2019.1 | 54.9% |
| `model.layers.21.mlp.up_proj.weight` | L21 | 0.9% | 1.76% | 2121.1 | 54.8% |
| `model.layers.19.mlp.up_proj.weight` | L19 | 0.9% | 1.77% | 1898.7 | 54.8% |
| `model.layers.22.mlp.up_proj.weight` | L22 | 0.9% | 1.75% | 2233.5 | 54.8% |
| `model.layers.13.mlp.gate_proj.weight` | L13 | 0.9% | 1.77% | 2120.8 | 54.9% |
| `model.layers.18.mlp.up_proj.weight` | L18 | 0.9% | 1.74% | 1979.4 | 54.8% |
| `model.layers.12.mlp.gate_proj.weight` | L12 | 0.9% | 1.80% | 2149.1 | 54.9% |
| `model.layers.23.mlp.up_proj.weight` | L23 | 0.9% | 1.73% | 2279.4 | 54.8% |
| `model.layers.20.mlp.down_proj.weight` | L20 | 0.9% | 1.77% | 2440.4 | 54.8% |
| `model.layers.21.mlp.down_proj.weight` | L21 | 0.9% | 1.77% | 2543.7 | 54.8% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 2.2% |
| L01 | 1.5% |
| L02 | 2.0% |
| L03 | 2.5% |
| L04 | 2.6% |
| L05 | 2.6% |
| L06 | 2.7% |
| L07 | 2.7% |
| L08 | 2.8% |
| L09 | 2.8% |
| L10 | 2.8% |
| L11 | 2.8% |
| L12 | 2.9% |
| L13 | 2.9% |
| L14 | 3.0% |
| L15 | 3.0% |
| L16 | 3.0% |
| L17 | 3.1% |
| L18 | 3.1% |
| L19 | 3.1% |
| L20 | 3.2% |
| L21 | 3.2% |
| L22 | 3.2% |
| L23 | 3.1% |
| L24 | 3.1% |
| L25 | 3.1% |
| L26 | 3.1% |
| L27 | 2.7% |
| global | 21.6% |

_elapsed 817.3s_
