# Δ anatomy: `unsloth/Llama-3.2-3B-Instruct` − `unsloth/Llama-3.2-3B`

- shared tensors: **254**, params: **3212.7M**
- global ‖Δ‖/‖θ_base‖: **14.75%**
- round-trip mismatch (worst tensor): **23118133** elements in `model.embed_tokens.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `mlp/gate_proj` | 28 | 24.6% | 15.36% |
| `mlp/up_proj` | 28 | 19.0% | 15.15% |
| `mlp/down_proj` | 28 | 18.8% | 15.34% |
| `embed` | 1 | 18.3% | 17.34% |
| `attn/q_proj` | 28 | 8.6% | 12.15% |
| `attn/o_proj` | 28 | 5.9% | 15.72% |
| `attn/k_proj` | 28 | 2.9% | 9.77% |
| `attn/v_proj` | 28 | 1.8% | 15.49% |
| `norm` | 56 | 0.1% | 2.45% |
| `other` | 1 | 0.0% | 0.72% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 3.5% | 4.2% | 5.1% | 6.5% | 8.5% | 11.7% | 16.6% | 24.1% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.embed_tokens.weight` | global | 18.3% | 17.34% | 694.1 | 53.6% |
| `model.layers.24.mlp.gate_proj.weight` | L24 | 1.0% | 15.58% | 2228.6 | 55.0% |
| `model.layers.23.mlp.gate_proj.weight` | L23 | 1.0% | 15.75% | 2220.8 | 55.1% |
| `model.layers.17.mlp.gate_proj.weight` | L17 | 1.0% | 16.14% | 2153.7 | 54.9% |
| `model.layers.16.mlp.gate_proj.weight` | L16 | 1.0% | 16.23% | 2126.9 | 54.9% |
| `model.layers.22.mlp.gate_proj.weight` | L22 | 1.0% | 15.98% | 2221.6 | 55.1% |
| `model.layers.25.mlp.gate_proj.weight` | L25 | 1.0% | 15.66% | 2185.9 | 54.9% |
| `model.layers.18.mlp.gate_proj.weight` | L18 | 1.0% | 16.12% | 2173.3 | 55.0% |
| `model.layers.15.mlp.gate_proj.weight` | L15 | 1.0% | 16.40% | 2100.5 | 54.8% |
| `model.layers.21.mlp.gate_proj.weight` | L21 | 1.0% | 16.03% | 2213.9 | 55.1% |
| `model.layers.20.mlp.gate_proj.weight` | L20 | 1.0% | 16.03% | 2192.5 | 55.1% |
| `model.layers.14.mlp.gate_proj.weight` | L14 | 1.0% | 16.91% | 2104.9 | 54.7% |
| `model.layers.19.mlp.gate_proj.weight` | L19 | 1.0% | 15.84% | 2184.1 | 55.0% |
| `model.layers.26.mlp.gate_proj.weight` | L26 | 1.0% | 15.14% | 2159.1 | 54.6% |
| `model.layers.13.mlp.gate_proj.weight` | L13 | 1.0% | 17.08% | 2079.7 | 54.5% |
| `model.layers.12.mlp.gate_proj.weight` | L12 | 0.9% | 17.23% | 2033.7 | 54.5% |
| `model.layers.11.mlp.gate_proj.weight` | L11 | 0.9% | 17.06% | 2035.1 | 54.5% |
| `model.layers.10.mlp.gate_proj.weight` | L10 | 0.9% | 16.70% | 2009.5 | 54.6% |
| `model.layers.9.mlp.gate_proj.weight` | L09 | 0.9% | 15.98% | 2034.1 | 54.7% |
| `model.layers.8.mlp.gate_proj.weight` | L08 | 0.9% | 15.58% | 2078.6 | 54.7% |
| `model.layers.27.mlp.gate_proj.weight` | L27 | 0.9% | 13.73% | 2082.7 | 54.6% |
| `model.layers.23.mlp.down_proj.weight` | L23 | 0.9% | 16.73% | 2343.3 | 54.8% |
| `model.layers.22.mlp.down_proj.weight` | L22 | 0.9% | 16.66% | 2361.9 | 54.9% |
| `model.layers.25.mlp.up_proj.weight` | L25 | 0.9% | 16.54% | 2204.7 | 54.6% |
| `model.layers.24.mlp.down_proj.weight` | L24 | 0.8% | 16.77% | 2303.7 | 54.6% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 2.0% |
| L01 | 2.0% |
| L02 | 2.3% |
| L03 | 2.3% |
| L04 | 2.3% |
| L05 | 2.4% |
| L06 | 2.5% |
| L07 | 2.6% |
| L08 | 2.7% |
| L09 | 2.8% |
| L10 | 2.9% |
| L11 | 2.9% |
| L12 | 3.0% |
| L13 | 3.0% |
| L14 | 3.0% |
| L15 | 3.1% |
| L16 | 3.2% |
| L17 | 3.3% |
| L18 | 3.3% |
| L19 | 3.2% |
| L20 | 3.4% |
| L21 | 3.5% |
| L22 | 3.5% |
| L23 | 3.5% |
| L24 | 3.5% |
| L25 | 3.4% |
| L26 | 3.3% |
| L27 | 2.9% |
| global | 18.3% |

_elapsed 391.4s_
