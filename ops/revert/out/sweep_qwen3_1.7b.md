# Δ anatomy: `Qwen/Qwen3-1.7B` − `Qwen/Qwen3-1.7B-Base`

- shared tensors: **310**, params: **1720.6M**
- global ‖Δ‖/‖θ_base‖: **5.43%**
- round-trip mismatch (worst tensor): **9803116** elements in `model.embed_tokens.weight`
- ⚠ asymmetric keys — only-base 0, only-it 1

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `mlp/gate_proj` | 28 | 24.9% | 9.83% |
| `mlp/up_proj` | 28 | 19.8% | 9.36% |
| `mlp/down_proj` | 28 | 19.4% | 9.49% |
| `embed` | 1 | 17.2% | 9.26% |
| `attn/q_proj` | 28 | 7.7% | 9.94% |
| `attn/o_proj` | 28 | 4.9% | 8.94% |
| `attn/k_proj` | 28 | 3.6% | 10.67% |
| `attn/v_proj` | 28 | 2.5% | 8.34% |
| `norm` | 56 | 0.0% | 0.04% |
| `attn/q_norm` | 28 | 0.0% | 0.28% |
| `attn/k_norm` | 28 | 0.0% | 0.15% |
| `other` | 1 | 0.0% | 0.17% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 2.2% | 3.3% | 4.7% | 6.7% | 9.7% | 14.1% | 21.0% | 31.5% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.embed_tokens.weight` | global | 17.2% | 9.26% | 710.1 | 51.2% |
| `model.layers.17.mlp.gate_proj.weight` | L17 | 1.3% | 13.57% | 1233.3 | 53.8% |
| `model.layers.18.mlp.gate_proj.weight` | L18 | 1.2% | 13.35% | 1258.1 | 53.9% |
| `model.layers.16.mlp.gate_proj.weight` | L16 | 1.2% | 13.31% | 1226.8 | 53.9% |
| `model.layers.15.mlp.gate_proj.weight` | L15 | 1.2% | 13.05% | 1212.1 | 53.9% |
| `model.layers.19.mlp.gate_proj.weight` | L19 | 1.2% | 12.78% | 1269.8 | 53.9% |
| `model.layers.14.mlp.gate_proj.weight` | L14 | 1.2% | 13.05% | 1237.7 | 54.0% |
| `model.layers.13.mlp.gate_proj.weight` | L13 | 1.1% | 12.34% | 1231.3 | 54.2% |
| `model.layers.20.mlp.gate_proj.weight` | L20 | 1.1% | 11.95% | 1299.2 | 54.0% |
| `model.layers.12.mlp.gate_proj.weight` | L12 | 1.1% | 11.68% | 1236.9 | 54.3% |
| `model.layers.17.mlp.up_proj.weight` | L17 | 1.0% | 11.05% | 1233.3 | 53.0% |
| `model.layers.18.mlp.up_proj.weight` | L18 | 1.0% | 10.98% | 1261.2 | 53.2% |
| `model.layers.21.mlp.gate_proj.weight` | L21 | 1.0% | 11.27% | 1321.7 | 53.9% |
| `model.layers.25.mlp.gate_proj.weight` | L25 | 1.0% | 11.17% | 1337.6 | 54.3% |
| `model.layers.11.mlp.gate_proj.weight` | L11 | 1.0% | 10.90% | 1229.9 | 54.3% |
| `model.layers.19.mlp.up_proj.weight` | L19 | 1.0% | 10.54% | 1268.5 | 53.2% |
| `model.layers.22.mlp.gate_proj.weight` | L22 | 1.0% | 10.75% | 1345.0 | 53.9% |
| `model.layers.24.mlp.gate_proj.weight` | L24 | 1.0% | 10.67% | 1363.2 | 54.1% |
| `model.layers.23.mlp.gate_proj.weight` | L23 | 1.0% | 10.52% | 1359.1 | 54.0% |
| `model.layers.16.mlp.up_proj.weight` | L16 | 1.0% | 10.97% | 1237.6 | 52.8% |
| `model.layers.20.mlp.up_proj.weight` | L20 | 1.0% | 10.08% | 1313.5 | 53.5% |
| `model.layers.26.mlp.gate_proj.weight` | L26 | 0.9% | 10.77% | 1319.7 | 54.2% |
| `model.layers.18.mlp.down_proj.weight` | L18 | 0.9% | 10.81% | 1327.7 | 52.8% |
| `model.layers.15.mlp.up_proj.weight` | L15 | 0.9% | 11.09% | 1222.2 | 52.7% |
| `model.layers.17.mlp.down_proj.weight` | L17 | 0.9% | 10.99% | 1334.6 | 52.4% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 1.4% |
| L01 | 1.3% |
| L02 | 1.4% |
| L03 | 1.6% |
| L04 | 1.7% |
| L05 | 1.9% |
| L06 | 2.1% |
| L07 | 2.2% |
| L08 | 2.5% |
| L09 | 2.6% |
| L10 | 2.8% |
| L11 | 3.1% |
| L12 | 3.5% |
| L13 | 3.6% |
| L14 | 3.8% |
| L15 | 3.8% |
| L16 | 3.9% |
| L17 | 4.0% |
| L18 | 4.1% |
| L19 | 4.0% |
| L20 | 3.8% |
| L21 | 3.7% |
| L22 | 3.5% |
| L23 | 3.5% |
| L24 | 3.5% |
| L25 | 3.5% |
| L26 | 3.2% |
| L27 | 2.7% |
| global | 17.2% |

_elapsed 154.6s_
