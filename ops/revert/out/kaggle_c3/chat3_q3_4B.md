# chat3: base answers under a QA prompt (greedy and sampled at T=1), degenerate dropped: `Qwen/Qwen3-4B`

base `Qwen/Qwen3-4B-Base` hidden (scoring only); kept 96 / 48 answers; T* = 1.4; gamma* = 0.6; dtype float16

| estimate | KL, all kept | greedy target | sampled T=1 target |
|---|---:|---:|---:|
| IT, chat template, T=1 | 3.6796 | 3.8212 | 3.5307 |
| IT, chat template, T* | 2.5227 | 2.6440 | 2.3952 |
| IT, QA prompt, T* | 1.1296 | 1.0872 | 1.1741 |
| rule A (q + newline), T* | 1.2770 | 1.2322 | 1.3242 |
| doc wrapper, T* | 1.2812 | 1.2241 | 1.3411 |
| rule A, T decays 2.0 -> T* | 1.2581 | 1.1995 | 1.3197 |
| few-shot document anchoring, T* | 1.3039 | 1.2697 | 1.3398 |
| raw-text KV flooding (1024 tok), T* | 1.3913 | 1.3519 | 1.4328 |
| rule A + top-1 penalty 1 nat (pos 0-4), T* | 1.2664 | 1.2193 | 1.3159 |
| family mixture, QA prompt, gamma=0.6 | 0.4560 | 0.4239 | 0.4896 |
| small base alone, QA prompt | 0.4631 | 0.4439 | 0.4834 |

Kept base answers (first 6):

- " The Earth's axis is tilted with respect to its orbital plane, so the Northern and Southern Hemispheres receive differen"
- ' A bicycle is a two-wheeled vehicle propelled by pedals. It consists of a frame, wheels, a chain, gears, and brakes. The'
- ' Tea is a popular beverage that has been consumed for thousands of years. It originated in China and was first cultivate'
- ' The immune system is trained to recognize and remember the pathogen, so that it can respond more quickly and efficientl'
- ' A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself. In other words'
- ' The water cycle, also known as the hydrologic cycle, describes the continuous movement of water on, above and below the'

Dropped (degenerate):

