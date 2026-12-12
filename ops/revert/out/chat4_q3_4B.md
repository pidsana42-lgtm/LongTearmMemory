# chat4: base answers under a QA prompt (greedy and sampled at T=1), degenerate dropped: `Qwen/Qwen3-4B`

base `Qwen/Qwen3-4B-Base` hidden (scoring only); kept 96 / 48 answers; T* = 1.4; gamma* = 0.6; dtype bfloat16

| estimate | KL, all kept | greedy target | sampled T=1 target |
|---|---:|---:|---:|
| IT, chat template, T* | 2.4654 | 2.5994 | 2.3276 |
| rule A (q + newline), T* | 1.2365 | 1.1894 | 1.2849 |
| rule A, power law T=0.8 g=0.85 | 1.1939 | 1.1459 | 1.2432 |
| rule A, entropy temperature a=0.3 b=0.5 | 1.3886 | 1.3504 | 1.4280 |
| median over 8 wrappers, T* | 1.1972 | 1.1333 | 1.2629 |
| rule A, late attention x0.7 (4 layers), T* | 1.1890 | 1.1170 | 1.2629 |
| family mixture, QA prompt, gamma=0.6 | 0.4356 | 0.4308 | 0.4405 |
| small base alone, QA prompt | 0.4315 | 0.4555 | 0.4069 |

Kept base answers (first 6):

- " The Earth's axis is tilted with respect to the plane of its orbit around the Sun, an angle known as the obliquity of th"
- ' A bicycle is a two-wheeled vehicle propelled by pedals. It consists of a frame, wheels, a chain, gears, and brakes. The'
- ' Tea is a popular beverage that has been consumed for centuries. It is made from the leaves of the Camellia sinensis pla'
- ' The immune system is trained to recognize the pathogen as foreign and to mount a response against it.\n A single-select '
- ' A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself. In other words'
- ' The water cycle, also known as the hydrologic cycle, describes the continuous movement of water on, above and below the'

Dropped (degenerate):

