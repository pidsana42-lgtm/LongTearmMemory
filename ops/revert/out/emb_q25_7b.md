# Embedding-row probe (untied): `Qwen/Qwen2.5-7B`

## `embed_tokens.weight`: `Qwen/Qwen2.5-7B-Instruct`

| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| padding (id >= len(tokenizer)) | 399 | 0.000% | 0.0000% | 1.000 | 0.00000 | 0.0e+00 | 0.0000% | 1.000 |
| count 0 | 114870 | 1.611% | 0.0000% | 0.063 | 0.99880 | 1.8e-04 | 1.6063% | 0.066 |
| count 1-9 | 22045 | 1.728% | 0.0000% | 0.000 | 0.99878 | 1.6e-04 | 1.7234% | 0.000 |
| count 10-999 | 14605 | 1.772% | 0.9671% | 0.000 | 0.99877 | 1.8e-04 | 1.7676% | 0.000 |
| count >= 1000 | 145 | 1.674% | 1.0603% | 0.000 | 0.99877 | 3.8e-04 | 1.6714% | 0.000 |

## `embed_tokens.weight`: `Qwen/Qwen2.5-Math-7B`

| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| padding (id >= len(tokenizer)) | 399 | 0.000% | 0.0000% | 1.000 | 0.00000 | 0.0e+00 | 0.0000% | 1.000 |
| count 0 | 114870 | 142.601% | 0.0000% | 0.017 | 0.31258 | 2.1e-01 | 126.1660% | 0.020 |
| count 1-9 | 22045 | 150.857% | 105.0719% | 0.000 | 0.41227 | 1.2e-01 | 139.9341% | 0.000 |
| count 10-999 | 14605 | 150.044% | 114.0521% | 0.000 | 0.49374 | 1.6e-01 | 141.5551% | 0.000 |
| count >= 1000 | 145 | 134.514% | 110.4340% | 0.000 | 0.81154 | 1.6e-01 | 132.7379% | 0.000 |

- `embed_tokens.weight` rows bit-identical between `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen2.5-Math-7B`: 2356 / 152064, of which equal to base: 2356

## `lm_head.weight`: `Qwen/Qwen2.5-7B-Instruct`

| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| padding (id >= len(tokenizer)) | 399 | 17.293% | 17.2927% | 0.000 | 0.98253 | 1.4e-06 | 17.2048% | 0.000 |
| count 0 | 114870 | 3.278% | 1.2203% | 0.000 | 0.99406 | 4.0e-03 | 3.2120% | 0.000 |
| count 1-9 | 22045 | 2.975% | 1.1523% | 0.000 | 0.99419 | 2.7e-03 | 2.9122% | 0.000 |
| count 10-999 | 14605 | 2.777% | 1.2265% | 0.000 | 0.99511 | 2.6e-03 | 2.7323% | 0.000 |
| count >= 1000 | 145 | 2.424% | 1.3970% | 0.000 | 0.99850 | 2.0e-03 | 2.4166% | 0.000 |

## `lm_head.weight`: `Qwen/Qwen2.5-Math-7B`

| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| padding (id >= len(tokenizer)) | 399 | 142.544% | 142.5424% | 0.000 | 0.71741 | 5.3e-06 | 139.7147% | 0.000 |
| count 0 | 114870 | 144.791% | 77.0017% | 0.000 | 0.45697 | 3.0e-01 | 135.1144% | 0.000 |
| count 1-9 | 22045 | 151.810% | 78.9936% | 0.000 | 0.68271 | 3.3e-01 | 145.6196% | 0.000 |
| count 10-999 | 14605 | 137.223% | 81.7331% | 0.000 | 0.94888 | 3.9e-01 | 135.2261% | 0.000 |
| count >= 1000 | 145 | 103.861% | 79.2756% | 0.000 | 1.08533 | 4.1e-01 | 102.5067% | 0.000 |

- `lm_head.weight` rows bit-identical between `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen2.5-Math-7B`: 0 / 152064, of which equal to base: 0

