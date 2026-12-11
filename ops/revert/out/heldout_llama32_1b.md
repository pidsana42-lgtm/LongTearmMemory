# MoTHer vs right-angle test (`unsloth/Llama-3.2-1B`)

15 releases; 145 shared tensors; MoTHer: 64 attention tensors, kurtosis on 16

| setting | method | root picked | its distance to base (oracle) | base picked? |
|---|---|---|---:|---|
| base hidden | MoTHer | `llama3.2_1b_chat_brainstorm-v3.2.1` | 6.65% | — |
| base hidden | MoTHer (rev) | `Llama-3.2-1B` | 24.95% | — |
| base hidden | kurtosis min | `HW2-supervised` | 26.26% | — |
| base hidden | kurtosis max | `llama3.2_1b_chat_brainstorm-v3.2.1` | 6.65% | — |
| base hidden | right-angle (ours) | `HW2-supervised` | 26.26% | — |
| base hidden | right-angle v2, collinear chains (ours) | `llama-3.2-1b-code-instruct` | 2.66% | — |
| base hidden | right-angle core (ours) | `llama-3.2-1b-code-instruct` | 2.66% | — |
| base hidden | right-angle combined, PRE-REGISTERED (ours) | `llama-3.2-1b-code-instruct` | 2.66% | — |
| base hidden | ORACLE best release | `llama-3.2-1b-code-instruct` | 2.66% | — |
| base included | MoTHer | `llama3.2_1b_chat_brainstorm-v3.2.1` | 6.65% | no |
| base included | MoTHer (rev) | `Llama-3.2-1B` | 24.95% | no |
| base included | kurtosis min | `HW2-supervised` | 26.26% | no |
| base included | kurtosis max | `llama3.2_1b_chat_brainstorm-v3.2.1` | 6.65% | no |
| base included | right-angle (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle v2, collinear chains (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle core (ours) | `<BASE>` | 0.00% | yes |
| base included | right-angle combined, PRE-REGISTERED (ours) | `<BASE>` | 0.00% | yes |
| base included | MoTHer tree | 13/15 edges leave the base | | |


Screen: {"candidates": 150, "readable": 149, "it_chain": 33, "near_base": 91, "heavy": 23}

rc=0
