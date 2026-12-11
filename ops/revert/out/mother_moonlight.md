# MoTHer vs right-angle test (`moonshotai/Moonlight-16B-A3B`)

5 releases; 5342 shared tensors; MoTHer: 108 attention tensors, kurtosis on 27

| setting | method | root picked | its distance to base (oracle) | base picked? |
|---|---|---|---:|---|
| base hidden | MoTHer | `Moonlight-16B-A3B-SFT-EchoMoE-teacher` | 2.41% | — |
| base hidden | MoTHer (rev) | `Kimi-VL-A3B-Thinking` | 39.28% | — |
| base hidden | kurtosis min | `Kimi-VL-A3B-Thinking` | 39.28% | — |
| base hidden | kurtosis max | `Moonlight-16B-A3B-SFT-EchoMoE-teacher` | 2.41% | — |
| base hidden | right-angle (ours) | `Kimi-VL-A3B-Instruct` | 31.91% | — |
| base hidden | right-angle v2, collinear chains (ours) | `Moonlight-16B-A3B-SFT-EchoMoE-teacher` | 2.41% | — |
| base hidden | ORACLE best release | `Moonlight-16B-A3B-SFT-EchoMoE-teacher` | 2.41% | — |
| base included | MoTHer | `Moonlight-16B-A3B-SFT-EchoMoE-teacher` | 2.41% | no |
| base included | MoTHer (rev) | `Kimi-VL-A3B-Thinking` | 39.28% | no |
| base included | kurtosis min | `Kimi-VL-A3B-Thinking` | 39.28% | no |
| base included | kurtosis max | `Moonlight-16B-A3B-SFT-EchoMoE-teacher` | 2.41% | no |
| base included | right-angle (ours) | `Kimi-VL-A3B-Instruct` | 31.91% | no |
| base included | right-angle v2, collinear chains (ours) | `<BASE>` | 0.00% | yes |
| base included | MoTHer tree | 1/5 edges leave the base | | |
