# Control-token subspace projection (base-free, no training): `Qwen/Qwen3-1.7B`, base `Qwen/Qwen3-1.7B-Base` hidden (tied: True)

16 wikitext-2 val (T selection) / test texts x 128 tokens; 12 base greedy chat answers. Singular values of the 4 control rows: 0.773, 0.289, 0.241, 0.192

| variant | T (val PPL) | val PPL | test KL (T sel) | chat KL T=1 | chat KL T=1.4 | chat KL (T sel) | best chat KL (oracle T) |
|---|---:|---:|---:|---:|---:|---:|---:|
| IT (no change) | 1.3 | 17.03 | 0.4373 | 2.4716 | 1.7085 | 1.8394 | 1.5140 (T=1.7) |
| reset 4 control rows (6.47 rule) | 1.3 | 17.03 | 0.4373 | 1.8703 | 1.3379 | 1.4144 | 1.2955 (T=1.5) |
| mask 4 control logits | 1.3 | 17.03 | 0.5018 | 878.3127 | 627.3085 | 675.5626 | 439.4962 (T=2.0) |
| project r=4, last 4 layers | 1.3 | 19.67 | 0.6004 | 2.7505 | 1.9002 | 2.0528 | 1.5948 (T=2.0) |
| project r=4, last 6 layers | 1.3 | 19.82 | 0.5992 | 2.8164 | 1.9713 | 2.1213 | 1.6920 (T=2.0) |
| project r=1, last 6 layers | 1.4 | 19.10 | 0.5923 | 3.5473 | 2.5509 | 2.5509 | 2.1754 (T=2.0) |
| project r=4, last 6 + reset rows | 1.3 | 19.82 | 0.5992 | 2.7320 | 1.9310 | 2.0698 | 1.7033 (T=1.7) |
| mask logits + reset rows | 1.3 | 17.03 | 0.5018 | 877.7451 | 626.9628 | 675.1643 | 439.4213 (T=2.0) |
