# Sign prior transfer: fit on `qwen25_05`, apply to `qwen25_15` (base only scores)

| setting | sign accuracy | share of ‖Δ‖² removed (oracle scale) | uses target base? |
|---|---:|---:|---|
| trivial: sign Δ = −sign w | 52.83% | 0.413% | no |
| **cross-size table (qwen25_05 → qwen25_15)** | **52.68%** | **1.010%** | **no** |
| within qwen25_05 (held-out elements) | 56.64% | 3.774% | — |
| within qwen25_15 (ceiling, fit on target) | 52.81% | 1.070% | yes |
| true 1-bit Δ (reference) | 100% | 53.51% | yes |

Cross-size sign accuracy by role: bias 51.2%, down_proj 52.8%, embed 56.9%, gate_proj 53.0%, k_proj 52.0%, norm 35.0%, o_proj 52.7%, q_proj 52.4%, up_proj 52.9%, v_proj 52.8%
