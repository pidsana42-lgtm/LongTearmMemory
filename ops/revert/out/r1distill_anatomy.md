# Δ anatomy: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` − `Qwen/Qwen2.5-Math-1.5B`

- shared tensors: **338**, params: **1543.7M**
- global ‖Δ‖/‖θ_base‖: **11.94%**
- round-trip mismatch (worst tensor): **7662352** elements in `model.embed_tokens.weight`
- ⚠ asymmetric keys — only-base 0, only-it 1

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `mlp/gate_proj` | 28 | 27.4% | 17.09% |
| `attn/o_proj` | 28 | 21.6% | 37.45% |
| `mlp/down_proj` | 28 | 20.6% | 15.66% |
| `mlp/up_proj` | 28 | 20.0% | 15.23% |
| `attn/q_proj` | 56 | 5.2% | 11.31% |
| `embed` | 1 | 3.8% | 11.35% |
| `attn/k_proj` | 56 | 0.8% | 1.53% |
| `attn/v_proj` | 56 | 0.4% | 11.26% |
| `norm` | 56 | 0.1% | 3.54% |
| `other` | 1 | 0.0% | 3.46% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 1.4% | 2.0% | 3.1% | 4.8% | 7.6% | 12.4% | 20.2% | 32.5% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.embed_tokens.weight` | global | 3.8% | 11.35% | 377.7 | 40.8% |
| `model.layers.20.mlp.gate_proj.weight` | L20 | 1.2% | 19.63% | 1123.9 | 54.7% |
| `model.layers.21.mlp.gate_proj.weight` | L21 | 1.2% | 19.42% | 1133.1 | 54.6% |
| `model.layers.16.mlp.gate_proj.weight` | L16 | 1.2% | 19.36% | 1109.6 | 54.5% |
| `model.layers.15.mlp.gate_proj.weight` | L15 | 1.2% | 19.18% | 1091.7 | 54.6% |
| `model.layers.17.mlp.gate_proj.weight` | L17 | 1.2% | 19.25% | 1100.6 | 54.6% |
| `model.layers.22.mlp.gate_proj.weight` | L22 | 1.2% | 18.81% | 1131.8 | 54.6% |
| `model.layers.19.mlp.gate_proj.weight` | L19 | 1.1% | 19.30% | 1124.4 | 54.5% |
| `model.layers.18.mlp.gate_proj.weight` | L18 | 1.1% | 19.04% | 1094.2 | 54.5% |
| `model.layers.26.self_attn.o_proj.weight` | L26 | 1.1% | 37.76% | 840.2 | 53.8% |
| `model.layers.23.mlp.gate_proj.weight` | L23 | 1.1% | 18.51% | 1154.1 | 54.8% |
| `model.layers.25.mlp.gate_proj.weight` | L25 | 1.1% | 18.79% | 1140.8 | 54.7% |
| `model.layers.24.mlp.gate_proj.weight` | L24 | 1.1% | 18.54% | 1144.6 | 54.8% |
| `model.layers.26.mlp.gate_proj.weight` | L26 | 1.1% | 18.78% | 1134.9 | 54.6% |
| `model.layers.14.mlp.gate_proj.weight` | L14 | 1.1% | 18.88% | 1127.3 | 54.7% |
| `model.layers.11.mlp.gate_proj.weight` | L11 | 1.1% | 17.70% | 1099.4 | 54.8% |
| `model.layers.13.mlp.gate_proj.weight` | L13 | 1.1% | 18.23% | 1111.3 | 54.7% |
| `model.layers.12.mlp.gate_proj.weight` | L12 | 1.1% | 17.91% | 1119.1 | 54.8% |
| `model.layers.25.self_attn.o_proj.weight` | L25 | 1.0% | 37.67% | 732.9 | 51.7% |
| `model.layers.27.self_attn.o_proj.weight` | L27 | 1.0% | 37.64% | 723.5 | 50.7% |
| `model.layers.24.self_attn.o_proj.weight` | L24 | 1.0% | 37.70% | 785.4 | 53.3% |
| `model.layers.10.mlp.gate_proj.weight` | L10 | 1.0% | 17.23% | 1112.6 | 54.8% |
| `model.layers.23.self_attn.o_proj.weight` | L23 | 1.0% | 38.31% | 726.1 | 52.8% |
| `model.layers.20.mlp.up_proj.weight` | L20 | 1.0% | 17.03% | 1130.7 | 54.2% |
| `model.layers.9.mlp.gate_proj.weight` | L09 | 0.9% | 16.80% | 1123.9 | 54.8% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 2.3% |
| L01 | 2.2% |
| L02 | 2.4% |
| L03 | 2.6% |
| L04 | 2.8% |
| L05 | 2.8% |
| L06 | 2.8% |
| L07 | 2.9% |
| L08 | 3.0% |
| L09 | 3.2% |
| L10 | 3.4% |
| L11 | 3.5% |
| L12 | 3.5% |
| L13 | 3.6% |
| L14 | 3.7% |
| L15 | 3.9% |
| L16 | 3.9% |
| L17 | 3.9% |
| L18 | 3.9% |
| L19 | 4.0% |
| L20 | 4.3% |
| L21 | 4.1% |
| L22 | 4.0% |
| L23 | 4.0% |
| L24 | 4.0% |
| L25 | 4.1% |
| L26 | 4.1% |
| L27 | 3.2% |
| global | 3.8% |

_elapsed 161.2s_
