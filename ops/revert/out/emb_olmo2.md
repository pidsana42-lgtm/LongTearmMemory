# Embedding-row probe (untied): `allenai/OLMo-2-0425-1B`

`embed_tokens.weight` allenai/OLMo-2-0425-1B-SFT: missing or shape None vs (100352, 2048)
`embed_tokens.weight` allenai/OLMo-2-0425-1B-DPO: missing or shape None vs (100352, 2048)
## `embed_tokens.weight`: `allenai/OLMo-2-0425-1B-Instruct`

| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| padding (id >= len(tokenizer)) | 74 | 141.515% | 137.9876% | 0.000 | -0.00295 | 3.0e-02 | 99.5749% | 0.000 |
| count 0 | 62518 | 138.251% | 0.1610% | 0.000 | 0.00639 | 2.9e-02 | 96.1503% | 0.000 |
| count 1-9 | 22375 | 132.985% | 106.3157% | 0.000 | 0.00506 | 2.6e-02 | 88.4694% | 0.000 |
| count 10-999 | 15229 | 132.428% | 106.5063% | 0.000 | 0.00616 | 2.6e-02 | 87.7706% | 0.000 |
| count >= 1000 | 156 | 134.269% | 107.2313% | 0.000 | 0.00859 | 2.1e-02 | 90.2275% | 0.000 |


`lm_head.weight` allenai/OLMo-2-0425-1B-SFT: missing or shape None vs (100352, 2048)
`lm_head.weight` allenai/OLMo-2-0425-1B-DPO: missing or shape None vs (100352, 2048)
## `lm_head.weight`: `allenai/OLMo-2-0425-1B-Instruct`

| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| padding (id >= len(tokenizer)) | 74 | 116.250% | 116.2484% | 0.000 | -0.00880 | 9.5e-06 | 57.7707% | 0.000 |
| count 0 | 62518 | 117.402% | 107.0021% | 0.000 | -0.00458 | 1.5e-02 | 60.7529% | 0.000 |
| count 1-9 | 22375 | 119.892% | 108.9711% | 0.000 | -0.00244 | 1.7e-02 | 66.0238% | 0.000 |
| count 10-999 | 15229 | 121.357% | 109.4991% | 0.000 | -0.00184 | 1.9e-02 | 68.5692% | 0.000 |
| count >= 1000 | 156 | 123.741% | 114.1256% | 0.000 | 0.00466 | 2.2e-02 | 73.3278% | 0.000 |


