# chat4: base answers under a QA prompt (greedy and sampled at T=1), degenerate dropped: `Qwen/Qwen3-1.7B`

base `Qwen/Qwen3-1.7B-Base` hidden (scoring only); kept 96 / 48 answers; T* = 1.4; gamma* = 0.7; dtype bfloat16

| estimate | KL, all kept | greedy target | sampled T=1 target |
|---|---:|---:|---:|
| IT, chat template, T* | 2.4918 | 2.6710 | 2.3125 |
| rule A (q + newline), T* | 1.2532 | 1.2799 | 1.2264 |
| rule A, power law T=0.8 g=0.85 | 1.1904 | 1.2084 | 1.1723 |
| rule A, entropy temperature a=0.2 b=0.5 | 1.4813 | 1.5538 | 1.4087 |
| median over 8 wrappers, T* | 1.1600 | 1.1587 | 1.1613 |
| rule A, late attention x0.7 (4 layers), T* | 1.1876 | 1.1867 | 1.1884 |
| family mixture, QA prompt, gamma=0.7 | 0.2672 | 0.2156 | 0.3188 |
| small base alone, QA prompt | 0.2894 | 0.2162 | 0.3626 |

Kept base answers (first 6):

- " The seasons on Earth are caused by the tilt of the Earth's axis relative to its orbit around the Sun.\n A single-select "
- " A bicycle works by using a combination of mechanical principles, including the transfer of energy from the rider's peda"
- ' Tea has a long and fascinating history that dates back thousands of years. The earliest known mention of tea comes from'
- ' Vaccines train the immune system to recognize and fight off specific pathogens, such as viruses or bacteria, without ca'
- ' A prime number is a number that is only divisible by 1 and itself.<|endoftext|>'
- ' The water cycle is the movement of water between the Earth and the atmosphere.\n A single-select problem: Is the questio'

Dropped (degenerate):

