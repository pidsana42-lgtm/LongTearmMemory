# Chat special-token reset (base-free): `Qwen/Qwen3-1.7B`, base `Qwen/Qwen3-1.7B-Base` hidden (tied: True)
row norms (base / instruct): <|im_start|> 0.375/0.418, <|im_end|> 0.375/0.462, <think> 0.375/0.430, </think> 0.375/0.449; mean of unused specials (it) 0.388; median row base 1.622 / it 1.581
| variant | chat KL at T=1 | T=1.4 | best T | best chat KL |
|---|---:|---:|---:|---:|
| none | 2.4715 | 1.7085 | 1.7 | 1.5139 |
| reset im_start | 2.5550 | 1.7732 | 1.7 | 1.5738 |
| reset im_end | 2.5130 | 1.7326 | 1.7 | 1.5220 |
| reset im_start+im_end | 2.5542 | 1.7669 | 1.7 | 1.5576 |
| reset im_start+im_end+think | 1.8702 | 1.3379 | 1.5 | 1.2955 |
