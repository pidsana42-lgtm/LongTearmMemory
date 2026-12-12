# Answer-opening variants (base-free, settings fixed in advance): `Qwen/Qwen3-1.7B`, base `Qwen/Qwen3-1.7B-Base` hidden

48 prompts; T* = 1.4; dtype float32.

| variant | chat KL | pos 0-4 | 5-9 | 10-19 | 20-47 |
|---|---:|---:|---:|---:|---:|
| rule A (q + newline), T* | 0.9039 | 4.128 | 1.489 | 0.638 | 0.289 |
| doc wrapper 1 (section/question), T* | 0.8565 | 3.851 | 1.425 | 0.584 | 0.290 |
| doc wrapper 2 (encyclopedia excerpt), T* | 0.8780 | 4.088 | 1.351 | 0.539 | 0.313 |
| rule A + position offset 1024 (sanity check) | 0.9039 | 4.128 | 1.489 | 0.638 | 0.289 |
| rule A, T decays 2.0 -> T* | 0.8737 | 3.742 | 1.560 | 0.654 | 0.290 |
| rule A, T decays 2.0 -> 1.0 | 0.8442 | 3.599 | 1.585 | 0.714 | 0.239 |

Base answer openings (first 8 tokens), all 48:

- 'Assistant: The seasons on Earth are caused'
- 'umably\numably\numably\numably\n'
- 'תשובת\nתשובת\n\nתשובת'
- 'umably\numably\numably\numably\n'
- '��态：��态：��态：状态：'
- 'umably\numably\numably\numably\n'
- '.waitKey\n.waitKey\n.waitKey\n.waitKey\n'
- 'umably\numably\numably\numably\n'
- 'תשובת\nתשובת\n\nתשובת'
- 'umably\numably\numably\numably\n'
- 'umably\numably\numably\numably\n'
- ' cook\n cook\n cook\n cook\n'
- 'umably\numably\numably\numably\n'
- '气候和天气的区别在于，气候是'
- 'umably\numably\numably\numably\n'
- '��态：��态：状态：状态：'
- 'Assistant: In economics, **inflation'
- 'Assistant: How do airplanes stay in the'
- 'תשובת\nתשובת\n\nתשובת'
- 'umably\numably\numably\numably\n'
- 'Assistant: A rainbow is a natural phenomenon'
- 'paque\npaque\npaque\npaque\n'
- 'umably\numably\numably\numably\n'
- 'أهد\n\nأهد\n\nأهد\n\nأهد\n\n'
- 'paque\npaque\npaque\npaque\n'
- '.WriteHeader\n.WriteHeader\n.WriteHeader\n.WriteHeader\n'
- 'paque\npaque\npaque\npaque\n'
- '.Gravity is a fundamental force of nature that'
- 'umably\numably\numably\numably\n'
- '��态: ��态: ��态:'
- 'umably\numably\numably\numably\n'
- 'umably\numably\numably\numably\n'
- 'umably\numably\numably\numably\n'
- '.AutoScaleMode\n.AutoScaleMode\n.AutoScaleMode\n.AutoScaleMode\n'
- 'umably\numably\numably\numably\n'
- 'umably\numably\numably\numably\n'
- 'umably\numably\numably\numably\n'
- 'umably\numably\numably\numably\n'
- 'umably\numably\numably\numably\n'
- 'umably\numably\numably\numably\n'
- 'umably\numably\numably\numably\n'
- '.fillText\n.fillText\n.fillText\n.fillText\n'
- 'Assistant: Clouds are primarily made of'
- 'תשובת\nתשובת\n\nתשובת'
- 'umably\numably\numably\numably\n'
- 'Assistant: The moon is made of rock'
- 'תשובת\nתשובת\n\nתשובת'
- 'Assistant: Why do we have time zones'
