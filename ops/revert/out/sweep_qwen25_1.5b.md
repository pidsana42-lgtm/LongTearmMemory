# Δ anatomy: `Qwen/Qwen2.5-1.5B-Instruct` − `Qwen/Qwen2.5-1.5B`

- shared tensors: **338**, params: **1543.7M**
- global ‖Δ‖/‖θ_base‖: **1.03%**
- round-trip mismatch (worst tensor): **2308143** elements in `model.embed_tokens.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `embed` | 1 | 43.0% | 2.77% |
| `mlp/gate_proj` | 28 | 17.8% | 1.23% |
| `mlp/up_proj` | 28 | 16.6% | 1.24% |
| `mlp/down_proj` | 28 | 16.4% | 1.28% |
| `attn/q_proj` | 56 | 2.8% | 0.68% |
| `attn/o_proj` | 28 | 2.6% | 1.25% |
| `attn/v_proj` | 56 | 0.4% | 1.12% |
| `attn/k_proj` | 56 | 0.4% | 0.10% |
| `norm` | 56 | 0.0% | 0.01% |
| `other` | 1 | 0.0% | 0.00% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 27.6% | 30.1% | 32.2% | 34.8% | 38.1% | 42.3% | 48.1% | 56.0% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.embed_tokens.weight` | global | 43.0% | 2.77% | 21.1 | 42.6% |
| `model.layers.20.mlp.gate_proj.weight` | L20 | 0.7% | 1.40% | 919.7 | 56.6% |
| `model.layers.21.mlp.gate_proj.weight` | L21 | 0.7% | 1.39% | 957.2 | 56.5% |
| `model.layers.19.mlp.gate_proj.weight` | L19 | 0.7% | 1.42% | 891.3 | 56.4% |
| `model.layers.18.mlp.gate_proj.weight` | L18 | 0.7% | 1.41% | 840.4 | 56.3% |
| `model.layers.17.mlp.gate_proj.weight` | L17 | 0.7% | 1.41% | 785.2 | 56.4% |
| `model.layers.22.mlp.gate_proj.weight` | L22 | 0.7% | 1.35% | 973.4 | 56.4% |
| `model.layers.16.mlp.gate_proj.weight` | L16 | 0.7% | 1.40% | 802.2 | 56.4% |
| `model.layers.26.mlp.gate_proj.weight` | L26 | 0.7% | 1.40% | 860.8 | 56.6% |
| `model.layers.25.mlp.gate_proj.weight` | L25 | 0.7% | 1.36% | 910.1 | 56.6% |
| `model.layers.21.mlp.up_proj.weight` | L21 | 0.7% | 1.29% | 956.6 | 56.4% |
| `model.layers.20.mlp.up_proj.weight` | L20 | 0.7% | 1.30% | 932.7 | 56.4% |
| `model.layers.23.mlp.gate_proj.weight` | L23 | 0.7% | 1.31% | 967.4 | 56.4% |
| `model.layers.15.mlp.gate_proj.weight` | L15 | 0.7% | 1.34% | 829.2 | 56.3% |
| `model.layers.24.mlp.gate_proj.weight` | L24 | 0.7% | 1.32% | 953.1 | 56.5% |
| `model.layers.25.mlp.up_proj.weight` | L25 | 0.7% | 1.24% | 916.0 | 56.4% |
| `model.layers.26.mlp.up_proj.weight` | L26 | 0.7% | 1.22% | 888.2 | 56.3% |
| `model.layers.22.mlp.up_proj.weight` | L22 | 0.7% | 1.28% | 968.9 | 56.2% |
| `model.layers.18.mlp.up_proj.weight` | L18 | 0.7% | 1.34% | 848.7 | 56.2% |
| `model.layers.19.mlp.up_proj.weight` | L19 | 0.7% | 1.30% | 902.3 | 56.2% |
| `model.layers.20.mlp.down_proj.weight` | L20 | 0.7% | 1.34% | 1095.2 | 56.4% |
| `model.layers.17.mlp.up_proj.weight` | L17 | 0.7% | 1.33% | 793.1 | 56.2% |
| `model.layers.25.mlp.down_proj.weight` | L25 | 0.7% | 1.24% | 1139.8 | 56.3% |
| `model.layers.27.mlp.gate_proj.weight` | L27 | 0.7% | 1.34% | 884.5 | 56.1% |
| `model.layers.21.mlp.down_proj.weight` | L21 | 0.7% | 1.32% | 1107.1 | 56.3% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 1.6% |
| L01 | 1.6% |
| L02 | 1.7% |
| L03 | 1.7% |
| L04 | 1.8% |
| L05 | 1.8% |
| L06 | 1.8% |
| L07 | 1.8% |
| L08 | 1.8% |
| L09 | 1.9% |
| L10 | 1.9% |
| L11 | 2.0% |
| L12 | 2.0% |
| L13 | 2.0% |
| L14 | 2.1% |
| L15 | 2.1% |
| L16 | 2.2% |
| L17 | 2.3% |
| L18 | 2.3% |
| L19 | 2.3% |
| L20 | 2.3% |
| L21 | 2.3% |
| L22 | 2.3% |
| L23 | 2.2% |
| L24 | 2.3% |
| L25 | 2.4% |
| L26 | 2.3% |
| L27 | 2.1% |
| global | 43.0% |

_elapsed 1218.8s_
