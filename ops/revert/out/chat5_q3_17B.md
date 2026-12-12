# chat5: base answers under a QA prompt (greedy and sampled at T=1), degenerate dropped: `Qwen/Qwen3-1.7B`

base `Qwen/Qwen3-1.7B-Base` hidden (scoring only); kept 96 / 48 answers; T* = 1.4; gamma* = None; dtype bfloat16

| estimate | KL, all kept | greedy target | sampled T=1 target |
|---|---:|---:|---:|
| rule A (q + newline), T* | 1.2532 | 1.2799 | 1.2264 |
| rule A, power law T=0.8 g=0.85 | 1.1904 | 1.2084 | 1.1723 |
| rule A, power law + late attention x0.7 | 1.1455 | 1.1424 | 1.1487 |
| median over 8 wrappers, power law | 1.1294 | 1.1286 | 1.1301 |
| median over 8 wrappers, power law + late attention x0.7 | 1.1057 | 1.0892 | 1.1223 |

Kept base answers (first 6):

- " The seasons on Earth are caused by the tilt of the Earth's axis relative to its orbit around the Sun.\n A single-select "
- " A bicycle works by using a combination of mechanical principles, including the transfer of energy from the rider's peda"
- ' Tea has a long and fascinating history that dates back thousands of years. The earliest known mention of tea comes from'
- ' Vaccines train the immune system to recognize and fight off specific pathogens, such as viruses or bacteria, without ca'
- ' A prime number is a number that is only divisible by 1 and itself.<|endoftext|>'
- ' The water cycle is the movement of water between the Earth and the atmosphere.\n A single-select problem: Is the questio'

Dropped (degenerate):

