# Δ anatomy: `ibm-granite/granite-3.3-2b-instruct` − `ibm-granite/granite-3.3-2b-base`

- shared tensors: **362**, params: **2432.9M**
- global ‖Δ‖/‖θ_base‖: **7.40%**
- round-trip mismatch (worst tensor): **830454** elements in `model.layers.38.mlp.gate_proj.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `norm` | 80 | 44.1% | 6.18% |
| `mlp/down_proj` | 40 | 12.8% | 11.71% |
| `mlp/gate_proj` | 40 | 12.3% | 12.29% |
| `other` | 1 | 12.0% | 6.00% |
| `mlp/up_proj` | 40 | 11.5% | 10.78% |
| `attn/o_proj` | 40 | 3.1% | 12.48% |
| `attn/q_proj` | 40 | 2.2% | 9.07% |
| `attn/v_proj` | 40 | 1.1% | 13.85% |
| `attn/k_proj` | 40 | 0.8% | 10.02% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 0.5% | 0.8% | 1.4% | 2.4% | 4.2% | 7.2% | 12.3% | 21.0% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.norm.weight` | global | 12.0% | 6.00% | 0.0 | 93.8% |
| `model.layers.38.input_layernorm.weight` | L38 | 1.7% | 6.11% | 0.0 | 92.3% |
| `model.layers.39.input_layernorm.weight` | L39 | 1.6% | 6.12% | 0.0 | 92.5% |
| `model.layers.37.input_layernorm.weight` | L37 | 1.4% | 6.26% | 0.0 | 92.6% |
| `model.layers.36.input_layernorm.weight` | L36 | 1.3% | 6.20% | 0.0 | 90.4% |
| `model.layers.34.input_layernorm.weight` | L34 | 1.3% | 6.20% | 0.0 | 90.1% |
| `model.layers.16.input_layernorm.weight` | L16 | 1.2% | 6.19% | 0.0 | 78.0% |
| `model.layers.35.input_layernorm.weight` | L35 | 1.2% | 6.19% | 0.0 | 88.5% |
| `model.layers.17.input_layernorm.weight` | L17 | 1.1% | 6.18% | 0.0 | 79.0% |
| `model.layers.26.input_layernorm.weight` | L26 | 1.1% | 6.18% | 0.0 | 90.8% |
| `model.layers.33.input_layernorm.weight` | L33 | 1.1% | 6.19% | 0.0 | 91.8% |
| `model.layers.31.input_layernorm.weight` | L31 | 1.1% | 6.18% | 0.0 | 91.5% |
| `model.layers.28.input_layernorm.weight` | L28 | 1.1% | 6.25% | 0.0 | 90.3% |
| `model.layers.25.input_layernorm.weight` | L25 | 1.0% | 6.23% | 0.0 | 89.1% |
| `model.layers.22.input_layernorm.weight` | L22 | 1.0% | 6.18% | 0.0 | 87.5% |
| `model.layers.19.input_layernorm.weight` | L19 | 1.0% | 6.17% | 0.0 | 83.9% |
| `model.layers.27.input_layernorm.weight` | L27 | 1.0% | 6.24% | 0.0 | 90.0% |
| `model.layers.30.input_layernorm.weight` | L30 | 1.0% | 6.20% | 0.0 | 92.2% |
| `model.layers.20.input_layernorm.weight` | L20 | 1.0% | 6.18% | 0.0 | 85.2% |
| `model.layers.23.input_layernorm.weight` | L23 | 0.9% | 6.23% | 0.0 | 90.6% |
| `model.layers.24.input_layernorm.weight` | L24 | 0.9% | 6.23% | 0.0 | 87.7% |
| `model.layers.14.input_layernorm.weight` | L14 | 0.9% | 6.17% | 0.0 | 80.2% |
| `model.layers.18.input_layernorm.weight` | L18 | 0.9% | 6.17% | 0.0 | 83.5% |
| `model.layers.32.input_layernorm.weight` | L32 | 0.8% | 6.19% | 0.0 | 91.6% |
| `model.layers.15.input_layernorm.weight` | L15 | 0.8% | 6.18% | 0.0 | 80.1% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 1.0% |
| L01 | 1.1% |
| L02 | 1.3% |
| L03 | 1.4% |
| L04 | 1.5% |
| L05 | 1.5% |
| L06 | 1.7% |
| L07 | 1.7% |
| L08 | 1.7% |
| L09 | 1.8% |
| L10 | 1.9% |
| L11 | 1.8% |
| L12 | 2.1% |
| L13 | 2.0% |
| L14 | 2.2% |
| L15 | 2.1% |
| L16 | 2.5% |
| L17 | 2.5% |
| L18 | 2.2% |
| L19 | 2.3% |
| L20 | 2.3% |
| L21 | 2.1% |
| L22 | 2.3% |
| L23 | 2.3% |
| L24 | 2.2% |
| L25 | 2.4% |
| L26 | 2.4% |
| L27 | 2.3% |
| L28 | 2.4% |
| L29 | 2.1% |
| L30 | 2.4% |
| L31 | 2.5% |
| L32 | 2.4% |
| L33 | 2.6% |
| L34 | 2.8% |
| L35 | 2.8% |
| L36 | 3.0% |
| L37 | 3.2% |
| L38 | 3.6% |
| L39 | 3.6% |
| global | 12.0% |

_elapsed 203.4s_
