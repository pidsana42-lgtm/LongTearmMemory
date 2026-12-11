# Δ anatomy: `Qwen/Qwen2.5-3B-Instruct` − `Qwen/Qwen2.5-3B`

- shared tensors: **434**, params: **3085.9M**
- global ‖Δ‖/‖θ_base‖: **1.27%**
- round-trip mismatch (worst tensor): **2964898** elements in `model.embed_tokens.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `embed` | 1 | 29.7% | 2.50% |
| `mlp/gate_proj` | 36 | 21.4% | 1.24% |
| `mlp/up_proj` | 36 | 20.1% | 1.22% |
| `mlp/down_proj` | 36 | 20.0% | 1.25% |
| `attn/q_proj` | 72 | 4.0% | 0.74% |
| `attn/o_proj` | 36 | 3.8% | 1.25% |
| `attn/k_proj` | 72 | 0.5% | 0.44% |
| `attn/v_proj` | 72 | 0.5% | 1.16% |
| `norm` | 72 | 0.0% | 0.01% |
| `other` | 1 | 0.0% | 0.00% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 18.0% | 20.3% | 22.3% | 24.7% | 27.9% | 32.1% | 38.0% | 46.1% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.embed_tokens.weight` | global | 29.7% | 2.50% | 35.8 | 44.5% |
| `model.layers.29.mlp.gate_proj.weight` | L29 | 0.8% | 1.36% | 1244.7 | 56.3% |
| `model.layers.30.mlp.gate_proj.weight` | L30 | 0.8% | 1.38% | 1265.2 | 56.2% |
| `model.layers.27.mlp.gate_proj.weight` | L27 | 0.8% | 1.37% | 1169.6 | 56.1% |
| `model.layers.28.mlp.gate_proj.weight` | L28 | 0.8% | 1.35% | 1206.6 | 56.2% |
| `model.layers.25.mlp.gate_proj.weight` | L25 | 0.7% | 1.39% | 1131.0 | 56.1% |
| `model.layers.26.mlp.gate_proj.weight` | L26 | 0.7% | 1.39% | 1179.3 | 56.0% |
| `model.layers.24.mlp.gate_proj.weight` | L24 | 0.7% | 1.39% | 1087.1 | 56.0% |
| `model.layers.31.mlp.gate_proj.weight` | L31 | 0.7% | 1.37% | 1273.6 | 55.9% |
| `model.layers.32.mlp.gate_proj.weight` | L32 | 0.7% | 1.35% | 1242.7 | 56.0% |
| `model.layers.30.mlp.up_proj.weight` | L30 | 0.7% | 1.26% | 1278.4 | 55.9% |
| `model.layers.29.mlp.up_proj.weight` | L29 | 0.7% | 1.28% | 1258.2 | 56.0% |
| `model.layers.33.mlp.gate_proj.weight` | L33 | 0.7% | 1.36% | 1205.7 | 56.0% |
| `model.layers.23.mlp.gate_proj.weight` | L23 | 0.7% | 1.36% | 1120.9 | 55.8% |
| `model.layers.28.mlp.up_proj.weight` | L28 | 0.7% | 1.27% | 1219.1 | 55.9% |
| `model.layers.27.mlp.up_proj.weight` | L27 | 0.7% | 1.27% | 1178.4 | 55.8% |
| `model.layers.22.mlp.gate_proj.weight` | L22 | 0.7% | 1.31% | 1118.3 | 55.8% |
| `model.layers.34.mlp.gate_proj.weight` | L34 | 0.7% | 1.35% | 1127.0 | 55.9% |
| `model.layers.25.mlp.up_proj.weight` | L25 | 0.7% | 1.29% | 1132.9 | 55.7% |
| `model.layers.29.mlp.down_proj.weight` | L29 | 0.7% | 1.30% | 1476.2 | 55.8% |
| `model.layers.31.mlp.up_proj.weight` | L31 | 0.7% | 1.22% | 1285.8 | 55.7% |
| `model.layers.32.mlp.up_proj.weight` | L32 | 0.7% | 1.22% | 1256.8 | 55.8% |
| `model.layers.26.mlp.up_proj.weight` | L26 | 0.7% | 1.26% | 1188.8 | 55.7% |
| `model.layers.30.mlp.down_proj.weight` | L30 | 0.7% | 1.29% | 1489.1 | 55.7% |
| `model.layers.21.mlp.gate_proj.weight` | L21 | 0.7% | 1.28% | 1109.4 | 55.7% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 1.7% |
| L01 | 0.4% |
| L02 | 0.5% |
| L03 | 0.9% |
| L04 | 1.1% |
| L05 | 1.5% |
| L06 | 1.6% |
| L07 | 1.7% |
| L08 | 1.9% |
| L09 | 1.8% |
| L10 | 1.9% |
| L11 | 1.9% |
| L12 | 1.9% |
| L13 | 2.0% |
| L14 | 2.0% |
| L15 | 2.0% |
| L16 | 2.0% |
| L17 | 2.1% |
| L18 | 2.1% |
| L19 | 2.1% |
| L20 | 2.1% |
| L21 | 2.2% |
| L22 | 2.2% |
| L23 | 2.3% |
| L24 | 2.3% |
| L25 | 2.4% |
| L26 | 2.4% |
| L27 | 2.4% |
| L28 | 2.4% |
| L29 | 2.5% |
| L30 | 2.5% |
| L31 | 2.4% |
| L32 | 2.4% |
| L33 | 2.4% |
| L34 | 2.3% |
| L35 | 2.1% |
| global | 29.7% |

_elapsed 235.2s_
