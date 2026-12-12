# Redesigned chat evaluation (base answers under a QA prompt, degenerate answers dropped): `Qwen/Qwen3-4B`

base `Qwen/Qwen3-4B-Base` hidden (scoring only); kept 48 / 48 answers; T* = 1.4; gamma* = 0.6; dtype float16

| estimate | KL, all kept | neutral12 | extra36 |
|---|---:|---:|---:|
| IT, chat template, T=1 | 3.8212 | 3.9710 | 3.7716 |
| IT, chat template, T* | 2.6440 | 2.7135 | 2.6211 |
| IT, QA prompt, T* | 1.0872 | 1.0364 | 1.1041 |
| rule A (q + newline), T* | 1.2322 | 1.1320 | 1.2653 |
| doc wrapper, T* | 1.2241 | 1.1601 | 1.2453 |
| rule A, T decays 2.0 -> T* | 1.1995 | 1.1144 | 1.2277 |
| family mixture, QA prompt, gamma=0.6 | 0.4239 | 0.3677 | 0.4425 |
| small base alone, QA prompt | 0.4439 | 0.3493 | 0.4752 |

Kept base answers (first 6):

- " The Earth's axis is tilted with respect to its orbital plane, so the Northern and Southern Hemispheres receive differen"
- ' A bicycle is a two-wheeled vehicle propelled by pedals. It consists of a frame, wheels, a chain, gears, and brakes. The'
- ' Tea is a popular beverage that has been consumed for thousands of years. It originated in China and was first cultivate'
- ' The immune system is trained to recognize and remember the pathogen, so that it can respond more quickly and efficientl'
- ' A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself. In other words'
- ' The water cycle, also known as the hydrologic cycle, describes the continuous movement of water on, above and below the'

Dropped (degenerate):

