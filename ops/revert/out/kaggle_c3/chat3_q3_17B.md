# chat3: base answers under a QA prompt (greedy and sampled at T=1), degenerate dropped: `Qwen/Qwen3-1.7B`

base `Qwen/Qwen3-1.7B-Base` hidden (scoring only); kept 96 / 48 answers; T* = 1.4; gamma* = 0.7; dtype float16

| estimate | KL, all kept | greedy target | sampled T=1 target |
|---|---:|---:|---:|
| IT, chat template, T=1 | 3.7436 | 3.9345 | 3.5398 |
| IT, chat template, T* | 2.4947 | 2.6772 | 2.2997 |
| IT, QA prompt, T* | 0.7851 | 0.7802 | 0.7903 |
| rule A (q + newline), T* | 1.2224 | 1.2446 | 1.1988 |
| doc wrapper, T* | 1.1867 | 1.1755 | 1.1987 |
| rule A, T decays 2.0 -> T* | 1.2345 | 1.2399 | 1.2288 |
| few-shot document anchoring, T* | 1.3709 | 1.3964 | 1.3438 |
| raw-text KV flooding (1024 tok), T* | 1.4128 | 1.4238 | 1.4010 |
| rule A + top-1 penalty 1 nat (pos 0-4), T* | 1.2185 | 1.2383 | 1.1973 |
| family mixture, QA prompt, gamma=0.7 | 0.2536 | 0.2105 | 0.2996 |
| small base alone, QA prompt | 0.2772 | 0.2115 | 0.3473 |

Kept base answers (first 6):

- " The seasons on Earth are caused by the tilt of the Earth's axis relative to its orbit around the Sun.\n A single-select "
- " A bicycle works by using a combination of mechanical principles, including the transfer of energy from the rider's peda"
- ' Tea has a long and fascinating history that dates back thousands of years. The origins of tea can be traced to China, w'
- ' Vaccines train the immune system to recognize and fight off specific pathogens, such as viruses or bacteria, without ca'
- ' A prime number is a number that has exactly two distinct positive divisors: 1 and itself. In other words, a prime numbe'
- ' The water cycle is the movement of water between the Earth and the atmosphere.\n A single-select problem: Is the questio'

Dropped (degenerate):

