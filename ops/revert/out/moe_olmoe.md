# MoE expert probe: `allenai/OLMoE-1B-7B-0924` -> `allenai/OLMoE-1B-7B-0924-Instruct`

## layer 0: 64 experts

expert rel‖Δ‖: min 5.989%, p10 6.483%, median 7.059%, max 8.303%; max bit-identical fraction 0.030

| tensor | rel ‖Δ‖ | bit-identical | fitted scale | residual after scale |
|---|---:|---:|---:|---:|
| expert 041 | 5.989% | 0.028 | 1.00051 | 5.989% |
| expert 023 | 6.101% | 0.029 | 1.00030 | 6.101% |
| expert 063 | 6.102% | 0.030 | 1.00006 | 6.102% |
| expert 017 | 6.320% | 0.028 | 1.00051 | 6.319% |
| expert 007 | 6.389% | 0.028 | 1.00012 | 6.389% |
| expert 022 | 7.979% | 0.022 | 1.00000 | 7.979% |
| expert 006 | 8.303% | 0.021 | 0.99955 | 8.303% |
| mlp.gate.weight | 2.902% | 0.055 | 1.00053 | 2.901% |
| self_attn.k_proj.weight | 10.338% | 0.007 | 0.99872 | 10.337% |
| self_attn.o_proj.weight | 11.241% | 0.013 | 0.99832 | 11.240% |
| self_attn.q_proj.weight | 11.104% | 0.006 | 1.00145 | 11.103% |
| self_attn.v_proj.weight | 7.697% | 0.021 | 1.00057 | 7.697% |

## layer 8: 64 experts

expert rel‖Δ‖: min 6.895%, p10 7.310%, median 7.731%, max 8.380%; max bit-identical fraction 0.026

| tensor | rel ‖Δ‖ | bit-identical | fitted scale | residual after scale |
|---|---:|---:|---:|---:|
| expert 044 | 6.895% | 0.026 | 1.00042 | 6.894% |
| expert 032 | 7.051% | 0.025 | 0.99997 | 7.051% |
| expert 026 | 7.076% | 0.025 | 1.00032 | 7.076% |
| expert 033 | 7.098% | 0.025 | 1.00033 | 7.098% |
| expert 027 | 7.127% | 0.025 | 0.99976 | 7.127% |
| expert 002 | 8.295% | 0.022 | 0.99972 | 8.295% |
| expert 007 | 8.380% | 0.021 | 0.99962 | 8.380% |
| mlp.gate.weight | 7.292% | 0.020 | 1.00905 | 7.235% |
| self_attn.k_proj.weight | 9.289% | 0.018 | 0.99995 | 9.289% |
| self_attn.o_proj.weight | 6.062% | 0.030 | 1.00003 | 6.062% |
| self_attn.q_proj.weight | 8.986% | 0.018 | 0.99939 | 8.986% |
| self_attn.v_proj.weight | 5.782% | 0.031 | 1.00031 | 5.782% |

## layer 15: 64 experts

expert rel‖Δ‖: min 5.242%, p10 5.833%, median 6.257%, max 6.906%; max bit-identical fraction 0.034

| tensor | rel ‖Δ‖ | bit-identical | fitted scale | residual after scale |
|---|---:|---:|---:|---:|
| expert 031 | 5.242% | 0.034 | 1.00092 | 5.242% |
| expert 043 | 5.301% | 0.034 | 1.00102 | 5.300% |
| expert 007 | 5.362% | 0.033 | 1.00055 | 5.362% |
| expert 000 | 5.401% | 0.033 | 1.00082 | 5.400% |
| expert 036 | 5.452% | 0.033 | 1.00074 | 5.451% |
| expert 045 | 6.822% | 0.026 | 0.99956 | 6.822% |
| expert 020 | 6.906% | 0.026 | 0.99979 | 6.906% |
| mlp.gate.weight | 5.891% | 0.025 | 0.99521 | 5.871% |
| self_attn.k_proj.weight | 10.271% | 0.017 | 1.00008 | 10.271% |
| self_attn.o_proj.weight | 5.510% | 0.031 | 0.99914 | 5.509% |
| self_attn.q_proj.weight | 9.719% | 0.018 | 0.99961 | 9.719% |
| self_attn.v_proj.weight | 4.998% | 0.035 | 0.99950 | 4.998% |
