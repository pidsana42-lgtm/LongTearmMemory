# Δ anatomy: `Qwen/Qwen3.5-0.8B` − `/tmp/rt/base`

- shared tensors: **488**, params: **873.4M**
- global ‖Δ‖/‖θ_base‖: **11.67%**
- round-trip mismatch (worst tensor): **6163857** elements in `model.language_model.embed_tokens.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `embed` | 1 | 44.7% | 25.63% |
| `lin_attn/in_proj_qkv` | 18 | 32.0% | 29.46% |
| `mlp/up_proj` | 24 | 20.5% | 52.11% |
| `mlp/gate_proj` | 24 | 0.8% | 6.99% |
| `mtp` | 15 | 0.8% | 7.07% |
| `mlp/down_proj` | 24 | 0.4% | 8.89% |
| `lin_attn/in_proj_z` | 18 | 0.4% | 6.36% |
| `attn/q_proj` | 6 | 0.2% | 6.25% |
| `lin_attn/out_proj` | 18 | 0.2% | 6.81% |
| `visual` | 153 | 0.1% | 0.34% |
| `attn/o_proj` | 6 | 0.0% | 4.73% |
| `attn/k_proj` | 6 | 0.0% | 7.09% |
| `attn/v_proj` | 6 | 0.0% | 4.08% |
| `lin_attn/in_proj_a` | 18 | 0.0% | 4.83% |
| `lin_attn/in_proj_b` | 18 | 0.0% | 6.20% |
| `lin_attn/conv1d` | 18 | 0.0% | 0.73% |
| `norm` | 49 | 0.0% | 0.20% |
| `attn/k_norm` | 6 | 0.0% | 0.29% |
| `attn/q_norm` | 6 | 0.0% | 0.28% |
| `lin_attn/norm` | 18 | 0.0% | 0.04% |
| `lin_attn/A_log` | 18 | 0.0% | 0.05% |
| `lin_attn/dt_bias` | 18 | 0.0% | 0.00% |

## Rank-energy curve (2-D tensors)

Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling for any LoRA / low-rank recovery probe.

| r | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| energy | 26.1% | 33.5% | 40.0% | 42.7% | 46.4% | 50.2% | 54.5% | 61.4% |

## Top 15 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.language_model.embed_tokens.weight` | global | 44.7% | 25.63% | 425.7 | 2.2% |
| `model.language_model.layers.14.linear_attn.in_proj_qkv.weight` | L14 | 31.1% | 94.01% | 25.5 | 13.4% |
| `model.language_model.layers.0.mlp.up_proj.weight` | L00 | 18.6% | 98.44% | 58.0 | 9.9% |
| `model.language_model.layers.11.mlp.up_proj.weight` | L11 | 1.4% | 68.57% | 353.7 | 8.0% |
| `mtp.layers.0.self_attn.q_proj.weight` | L00 | 0.2% | 13.29% | 528.8 | 51.1% |
| `mtp.layers.0.mlp.gate_proj.weight` | L00 | 0.2% | 14.17% | 726.2 | 53.5% |
| `mtp.layers.0.mlp.up_proj.weight` | L00 | 0.1% | 15.62% | 714.3 | 53.1% |
| `mtp.layers.0.mlp.down_proj.weight` | L00 | 0.1% | 17.47% | 648.4 | 51.6% |
| `model.language_model.layers.21.linear_attn.in_proj_qkv.weight` | L21 | 0.1% | 5.27% | 667.2 | 52.3% |
| `model.language_model.layers.18.linear_attn.in_proj_qkv.weight` | L18 | 0.1% | 5.05% | 665.3 | 51.9% |
| `model.language_model.layers.17.linear_attn.in_proj_qkv.weight` | L17 | 0.1% | 5.23% | 677.0 | 52.1% |
| `model.language_model.layers.16.linear_attn.in_proj_qkv.weight` | L16 | 0.1% | 5.31% | 692.8 | 52.4% |
| `model.language_model.layers.20.linear_attn.in_proj_qkv.weight` | L20 | 0.1% | 4.68% | 702.5 | 53.0% |
| `model.language_model.layers.22.linear_attn.in_proj_qkv.weight` | L22 | 0.1% | 5.43% | 687.4 | 52.1% |
| `model.language_model.layers.13.linear_attn.in_proj_qkv.weight` | L13 | 0.1% | 5.95% | 717.0 | 52.9% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 19.4% |
| L01 | 0.1% |
| L02 | 0.1% |
| L03 | 0.1% |
| L04 | 0.1% |
| L05 | 0.1% |
| L06 | 0.1% |
| L07 | 0.1% |
| L08 | 0.1% |
| L09 | 0.1% |
| L10 | 0.1% |
| L11 | 1.5% |
| L12 | 0.2% |
| L13 | 0.2% |
| L14 | 31.2% |
| L15 | 0.1% |
| L16 | 0.2% |
| L17 | 0.2% |
| L18 | 0.2% |
| L19 | 0.2% |
| L20 | 0.2% |
| L21 | 0.2% |
| L22 | 0.2% |
| L23 | 0.1% |
| global | 44.7% |
| mtp | 0.0% |
| visual | 0.1% |

_elapsed 60.2s_
