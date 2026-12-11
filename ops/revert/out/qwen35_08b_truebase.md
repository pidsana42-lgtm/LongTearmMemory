# Δ anatomy: `Qwen/Qwen3.5-0.8B` − `ops/revert/tmp/base_dir`

- shared tensors: **488**, params: **873.4M**
- global ‖Δ‖/‖θ_base‖: **2.83%**
- round-trip mismatch (worst tensor): **3774062** elements in `model.language_model.embed_tokens.weight`

## Where the delta lives (by module role)

| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |
|---|---:|---:|---:|
| `embed` | 1 | 27.9% | 4.46% |
| `lin_attn/in_proj_qkv` | 18 | 15.7% | 5.18% |
| `mlp/gate_proj` | 24 | 13.2% | 6.99% |
| `mtp` | 15 | 13.1% | 7.07% |
| `mlp/up_proj` | 24 | 8.0% | 9.10% |
| `mlp/down_proj` | 24 | 6.9% | 8.89% |
| `lin_attn/in_proj_z` | 18 | 5.9% | 6.36% |
| `attn/q_proj` | 6 | 3.7% | 6.25% |
| `lin_attn/out_proj` | 18 | 3.3% | 6.81% |
| `visual` | 153 | 1.0% | 0.34% |
| `attn/o_proj` | 6 | 0.7% | 4.73% |
| `attn/k_proj` | 6 | 0.3% | 7.09% |
| `attn/v_proj` | 6 | 0.2% | 4.08% |
| `lin_attn/in_proj_a` | 18 | 0.1% | 4.83% |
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
| energy | 2.1% | 3.2% | 4.8% | 7.2% | 10.9% | 16.7% | 25.6% | 39.2% |

## Top 25 tensors by ‖Δ‖²

| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |
|---|---|---:|---:|---:|---:|
| `model.language_model.embed_tokens.weight` | global | 27.9% | 4.46% | 641.1 | 52.2% |
| `mtp.layers.0.self_attn.q_proj.weight` | L00 | 4.1% | 13.29% | 528.8 | 51.1% |
| `mtp.layers.0.mlp.gate_proj.weight` | L00 | 3.7% | 14.16% | 726.2 | 53.5% |
| `mtp.layers.0.mlp.up_proj.weight` | L00 | 2.1% | 15.61% | 714.3 | 53.1% |
| `mtp.layers.0.mlp.down_proj.weight` | L00 | 1.7% | 17.47% | 648.4 | 51.6% |
| `model.language_model.layers.21.linear_attn.in_proj_qkv.weight` | L21 | 1.3% | 5.27% | 667.2 | 52.3% |
| `model.language_model.layers.18.linear_attn.in_proj_qkv.weight` | L18 | 1.3% | 5.05% | 665.3 | 51.9% |
| `model.language_model.layers.17.linear_attn.in_proj_qkv.weight` | L17 | 1.2% | 5.23% | 677.0 | 52.1% |
| `model.language_model.layers.16.linear_attn.in_proj_qkv.weight` | L16 | 1.1% | 5.31% | 692.8 | 52.4% |
| `model.language_model.layers.20.linear_attn.in_proj_qkv.weight` | L20 | 1.1% | 4.68% | 702.5 | 53.0% |
| `model.language_model.layers.22.linear_attn.in_proj_qkv.weight` | L22 | 1.0% | 5.43% | 687.4 | 52.1% |
| `model.language_model.layers.13.linear_attn.in_proj_qkv.weight` | L13 | 1.0% | 5.95% | 717.0 | 52.9% |
| `model.language_model.layers.14.linear_attn.in_proj_qkv.weight` | L14 | 0.9% | 5.85% | 718.9 | 52.5% |
| `model.language_model.layers.12.linear_attn.in_proj_qkv.weight` | L12 | 0.9% | 5.55% | 703.0 | 52.6% |
| `mtp.layers.0.self_attn.o_proj.weight` | L00 | 0.9% | 11.51% | 505.7 | 42.7% |
| `model.language_model.layers.19.self_attn.q_proj.weight` | L19 | 0.8% | 7.38% | 666.6 | 53.2% |
| `model.language_model.layers.18.mlp.gate_proj.weight` | L18 | 0.8% | 6.89% | 727.4 | 54.0% |
| `model.language_model.layers.9.linear_attn.in_proj_qkv.weight` | L09 | 0.8% | 5.72% | 705.7 | 52.8% |
| `model.language_model.layers.15.self_attn.q_proj.weight` | L15 | 0.8% | 7.23% | 672.4 | 52.6% |
| `model.visual.merger.linear_fc1.weight` | visual | 0.8% | 6.42% | 805.6 | 54.8% |
| `model.language_model.layers.21.mlp.gate_proj.weight` | L21 | 0.7% | 6.97% | 733.7 | 54.0% |
| `model.language_model.layers.17.mlp.gate_proj.weight` | L17 | 0.7% | 7.11% | 719.8 | 53.9% |
| `model.language_model.layers.10.linear_attn.in_proj_qkv.weight` | L10 | 0.7% | 5.52% | 717.5 | 52.6% |
| `model.language_model.layers.22.mlp.gate_proj.weight` | L22 | 0.7% | 6.76% | 721.9 | 53.6% |
| `model.language_model.layers.19.mlp.gate_proj.weight` | L19 | 0.7% | 6.92% | 742.5 | 53.9% |

## Delta mass by layer

| layer | % of ‖Δ‖² |
|---|---:|
| L00 | 14.0% |
| L01 | 1.5% |
| L02 | 1.6% |
| L03 | 1.3% |
| L04 | 1.8% |
| L05 | 1.9% |
| L06 | 2.1% |
| L07 | 1.6% |
| L08 | 2.3% |
| L09 | 2.5% |
| L10 | 2.4% |
| L11 | 2.1% |
| L12 | 3.0% |
| L13 | 3.1% |
| L14 | 3.0% |
| L15 | 2.4% |
| L16 | 3.2% |
| L17 | 3.4% |
| L18 | 3.4% |
| L19 | 2.6% |
| L20 | 3.2% |
| L21 | 3.4% |
| L22 | 3.2% |
| L23 | 1.9% |
| global | 27.9% |
| mtp | 0.2% |
| visual | 1.0% |

_elapsed 42.5s_
