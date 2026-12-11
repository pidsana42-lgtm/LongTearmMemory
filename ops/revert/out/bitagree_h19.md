# Bitwise sibling agreement: `Qwen/Qwen2.5-0.5B`, 19 children

| tensor | children | mean frac. bit-identical to base | median err | k=2 coverage | k=2 precision | k=2 err | k=3 coverage | k=3 precision | k=3 err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| layers.2.self_attn.q_proj.weight | 19 | 0.057 | 1.615% | 0.735 | 0.233 | 3.762% | 0.270 | 0.499 | 1.839% |
| layers.6.mlp.gate_proj.weight | 19 | 0.056 | 1.832% | 0.745 | 0.228 | 4.376% | 0.256 | 0.498 | 2.070% |
| layers.12.mlp.down_proj.weight | 19 | 0.049 | 1.899% | 0.733 | 0.182 | 4.357% | 0.238 | 0.420 | 2.169% |
| layers.12.self_attn.v_proj.weight | 19 | 0.053 | 1.756% | 0.762 | 0.182 | 4.077% | 0.265 | 0.406 | 2.072% |
| layers.18.self_attn.o_proj.weight | 19 | 0.050 | 2.009% | 0.715 | 0.196 | 4.657% | 0.220 | 0.463 | 2.254% |
| layers.22.mlp.up_proj.weight | 19 | 0.062 | 1.848% | 0.752 | 0.244 | 4.400% | 0.257 | 0.504 | 2.104% |
| layers.12.input_layernorm.weight | 19 | 0.794 | 0.001% | 1.000 | 1.000 | 0.000% | 1.000 | 1.000 | 0.000% |
| norm.weight | 19 | 0.874 | 0.000% | 1.000 | 1.000 | 0.000% | 1.000 | 1.000 | 0.000% |

pooled error over the sampled tensors: 2: 1.496%, 3: 0.721%, 4: 0.639%, 6: 0.635%, median: 0.635%
