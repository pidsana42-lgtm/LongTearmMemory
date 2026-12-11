# Embedding-row probe (untied): `allenai/OLMoE-1B-7B-0924`

## `embed_tokens.weight`: `allenai/OLMoE-1B-7B-0924-Instruct`

| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| padding (id >= len(tokenizer)) | 24 | 0.000% | 0.0000% | 0.958 | 1.00000 | 0.0e+00 | 0.0000% | 0.958 |
| count 0 | 18239 | 10.756% | 0.0000% | 0.029 | 0.99944 | 5.9e-03 | 10.7435% | 0.030 |
| count 1-9 | 16508 | 11.662% | 0.0000% | 0.000 | 0.99934 | 6.5e-03 | 11.6522% | 0.000 |
| count 10-999 | 15370 | 13.928% | 0.1248% | 0.000 | 0.99967 | 7.5e-03 | 13.9107% | 0.000 |
| count >= 1000 | 163 | 23.053% | 12.1128% | 0.000 | 1.00720 | 1.1e-02 | 23.0356% | 0.000 |

## `embed_tokens.weight`: `allenai/OLMoE-1B-7B-0924-SFT`

| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| padding (id >= len(tokenizer)) | 24 | 0.000% | 0.0000% | 1.000 | 1.00000 | 0.0e+00 | 0.0000% | 1.000 |
| count 0 | 18239 | 10.752% | 0.0000% | 0.031 | 0.99944 | 5.9e-03 | 10.7395% | 0.031 |
| count 1-9 | 16508 | 11.657% | 0.0000% | 0.000 | 0.99935 | 6.5e-03 | 11.6461% | 0.000 |
| count 10-999 | 15370 | 13.928% | 0.0000% | 0.000 | 0.99968 | 7.5e-03 | 13.9077% | 0.000 |
| count >= 1000 | 163 | 23.029% | 12.0771% | 0.000 | 1.00721 | 1.1e-02 | 23.0276% | 0.000 |

- `embed_tokens.weight` rows bit-identical between `allenai/OLMoE-1B-7B-0924-Instruct` and `allenai/OLMoE-1B-7B-0924-SFT`: 1521 / 50304, of which equal to base: 557

## `lm_head.weight`: `allenai/OLMoE-1B-7B-0924-Instruct`

| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| padding (id >= len(tokenizer)) | 24 | 3.386% | 3.3860% | 0.000 | 1.00208 | 2.7e-07 | 3.3798% | 0.000 |
| count 0 | 18239 | 4.941% | 1.9901% | 0.000 | 0.99851 | 5.7e-03 | 4.9231% | 0.000 |
| count 1-9 | 16508 | 4.995% | 2.2323% | 0.000 | 0.99893 | 4.9e-03 | 4.9816% | 0.000 |
| count 10-999 | 15370 | 5.035% | 2.1232% | 0.000 | 1.00035 | 5.8e-03 | 5.0133% | 0.000 |
| count >= 1000 | 163 | 4.833% | 2.6598% | 0.000 | 1.01057 | 9.7e-03 | 4.5899% | 0.000 |

## `lm_head.weight`: `allenai/OLMoE-1B-7B-0924-SFT`

| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| padding (id >= len(tokenizer)) | 24 | 3.386% | 3.3860% | 0.000 | 1.00208 | 3.1e-07 | 3.3798% | 0.000 |
| count 0 | 18239 | 4.940% | 1.9918% | 0.000 | 0.99851 | 5.7e-03 | 4.9226% | 0.000 |
| count 1-9 | 16508 | 4.995% | 2.2318% | 0.000 | 0.99892 | 4.9e-03 | 4.9809% | 0.000 |
| count 10-999 | 15370 | 5.035% | 2.1277% | 0.000 | 1.00035 | 5.8e-03 | 5.0126% | 0.000 |
| count >= 1000 | 163 | 4.831% | 2.6555% | 0.000 | 1.01062 | 9.8e-03 | 4.5881% | 0.000 |

- `lm_head.weight` rows bit-identical between `allenai/OLMoE-1B-7B-0924-Instruct` and `allenai/OLMoE-1B-7B-0924-SFT`: 0 / 50304, of which equal to base: 0

