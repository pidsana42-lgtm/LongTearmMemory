# Δ anatomy: `Qwen/Qwen2.5-0.5B-Instruct` − `Qwen/Qwen2.5-0.5B`

- shared tensors: **290**, params: **494.0M**
- global ‖Δ‖/‖θ_base‖: **4.18%**
- round-trip mismatch (worst tensor): **5202071** elements in `model.embed_tokens.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `embed` | 1 | 31.3% | 11.16% |
| `mlp/gate_proj` | 24 | 23.2% | 7.87% |
| `mlp/up_proj` | 24 | 18.8% | 7.97% |
| `mlp/down_proj` | 24 | 15.3% | 7.49% |
| `attn/q_proj` | 48 | 7.2% | 2.52% |
| `attn/o_proj` | 24 | 2.2% | 6.60% |
| `attn/k_proj` | 48 | 0.8% | 0.62% |
| `other` | 1 | 0.8% | 1.48% |
| `attn/v_proj` | 48 | 0.2% | 3.98% |
| `norm` | 48 | 0.2% | 0.46% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 7.4% | 9.6% | 10.8% | 12.4% | 14.8% | 18.7% | 25.3% | 36.2% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.embed_tokens.weight` | global | 31.3% | 11.16% | 276.4 | 52.8% |
| `model.layers.0.self_attn.q_proj.weight` | L00 | 1.4% | 7.16% | 54.2 | 46.6% |
| `model.layers.10.mlp.gate_proj.weight` | L10 | 1.2% | 8.94% | 766.9 | 53.0% |
| `model.layers.12.mlp.gate_proj.weight` | L12 | 1.2% | 9.19% | 768.4 | 53.2% |
| `model.layers.8.mlp.gate_proj.weight` | L08 | 1.1% | 8.43% | 779.2 | 53.2% |
| `model.layers.9.mlp.gate_proj.weight` | L09 | 1.1% | 8.92% | 774.5 | 53.6% |
| `model.layers.14.mlp.gate_proj.weight` | L14 | 1.1% | 8.94% | 775.6 | 53.4% |
| `model.layers.5.mlp.gate_proj.weight` | L05 | 1.1% | 7.32% | 797.5 | 53.9% |
| `model.layers.11.mlp.gate_proj.weight` | L11 | 1.1% | 9.13% | 767.3 | 53.5% |
| `model.layers.15.mlp.gate_proj.weight` | L15 | 1.1% | 8.80% | 771.1 | 53.0% |
| `model.layers.13.mlp.gate_proj.weight` | L13 | 1.1% | 9.10% | 771.2 | 53.4% |
| `model.layers.16.mlp.gate_proj.weight` | L16 | 1.1% | 8.26% | 779.1 | 53.5% |
| `model.layers.17.mlp.gate_proj.weight` | L17 | 1.0% | 7.86% | 780.7 | 54.0% |
| `model.layers.4.mlp.gate_proj.weight` | L04 | 1.0% | 7.48% | 801.0 | 54.4% |
| `model.layers.7.mlp.gate_proj.weight` | L07 | 1.0% | 7.93% | 795.3 | 54.4% |
| `model.layers.18.mlp.gate_proj.weight` | L18 | 0.9% | 7.83% | 783.8 | 54.3% |
| `model.layers.14.mlp.up_proj.weight` | L14 | 0.9% | 8.49% | 780.6 | 53.6% |
| `model.layers.12.mlp.up_proj.weight` | L12 | 0.9% | 8.58% | 776.3 | 53.7% |
| `model.layers.15.mlp.up_proj.weight` | L15 | 0.9% | 8.17% | 779.1 | 53.4% |
| `model.layers.13.mlp.up_proj.weight` | L13 | 0.9% | 8.34% | 778.0 | 53.8% |
| `model.layers.21.mlp.up_proj.weight` | L21 | 0.9% | 7.79% | 778.8 | 53.8% |
| `model.layers.10.mlp.up_proj.weight` | L10 | 0.9% | 8.71% | 772.6 | 53.6% |
| `model.layers.22.mlp.up_proj.weight` | L22 | 0.9% | 7.71% | 782.9 | 53.8% |
| `model.layers.20.mlp.up_proj.weight` | L20 | 0.9% | 7.85% | 781.8 | 53.5% |
| `model.layers.16.mlp.up_proj.weight` | L16 | 0.9% | 8.37% | 781.5 | 53.6% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 3.4% |
| L01 | 2.4% |
| L02 | 2.3% |
| L03 | 2.4% |
| L04 | 2.6% |
| L05 | 2.5% |
| L06 | 2.5% |
| L07 | 2.6% |
| L08 | 3.0% |
| L09 | 3.1% |
| L10 | 3.2% |
| L11 | 3.1% |
| L12 | 3.2% |
| L13 | 3.0% |
| L14 | 3.1% |
| L15 | 3.0% |
| L16 | 2.9% |
| L17 | 3.0% |
| L18 | 2.9% |
| L19 | 2.8% |
| L20 | 2.8% |
| L21 | 2.8% |
| L22 | 2.9% |
| L23 | 2.5% |
| global | 32.0% |

_elapsed 27.2s_
