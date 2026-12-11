# Base candidate among official variants (`moonshotai/Moonlight-16B-A3B` hidden)

- 5 variants on 5342 shared tensors; chain threshold 264.616
- **base-free pick: `moonshotai/Kimi-VL-A3B-Thinking`** -> oracle rel. error **39.28%** (known post-trained release: 3.46%)
- oracle best variant: `McGill-NLP/Moonlight-16B-A3B-SFT-EchoMoE-teacher`; largest ‖θ‖ (norm signature): `McGill-NLP/Moonlight-16B-A3B-SFT-EchoMoE-teacher`
- **right-angle root test (no base): `moonshotai/Kimi-VL-A3B-Instruct`** (score 0.180) -> oracle rel. error **31.91%**; scores: `Kimi-VL-A3B-Instruct` 0.180, `Moonlight-16B-A3B-Instruct` 0.252, `Moonlight-16B-A3B-SFT-EchoMoE-teacher` 0.253, `Kimi-VL-A3B-Thinking-2506` 0.447, `Kimi-VL-A3B-Thinking` 0.469
- medoid rule (no base): `moonshotai/Kimi-VL-A3B-Instruct` -> oracle rel. error **31.91%**
- orthogonal apex over chain representatives (no base): **31.40%**, predicted ‖h‖ 5.32%

| variant | cluster | post-trained cluster? | dist to post (no base) | ‖θ‖ (no base) | ‖θ−θ_base‖/‖θ_base‖ (oracle) |
|---|---:|---|---:|---:|---:|
| `McGill-NLP/Moonlight-16B-A3B-SFT-EchoMoE-teacher` | 0 | yes | 0.000 | 3313.61 | 2.41% |
| `moonshotai/Moonlight-16B-A3B-Instruct` | 0 | yes | 0.000 | 3313.24 | 3.46% |
| `moonshotai/Kimi-VL-A3B-Instruct` | 1 | no | 1058.464 | 3041.08 | 31.91% |
| `moonshotai/Kimi-VL-A3B-Thinking-2506` | 3 | no | 1183.220 | 2929.53 | 35.71% |
| `moonshotai/Kimi-VL-A3B-Thinking` | 2 | no | 1301.785 | 2920.37 | 39.28% |

Skipped / coverage: `moonshotai/Moonlight-16B-A3B-Instruct` shares 100%; `moonshotai/Kimi-VL-A3B-Instruct` shares 100%; `moonshotai/Kimi-VL-A3B-Thinking` shares 100%; `moonshotai/Kimi-VL-A3B-Thinking-2506` shares 100%; `McGill-NLP/Moonlight-16B-A3B-SFT-EchoMoE-teacher` shares 100%
