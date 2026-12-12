# Answer-opening variants (base-free, settings fixed in advance): `Qwen/Qwen3-4B`, base `Qwen/Qwen3-4B-Base` hidden

48 prompts; T* = 1.4; dtype float16. Chat KL(base || est) along the base's greedy chat answers.

| variant | chat KL | pos 0-4 | 5-9 | 10-19 | 20-47 |
|---|---:|---:|---:|---:|---:|
| rule A (q + newline), T* | 1.0404 | 3.780 | 1.440 | 0.825 | 0.557 |
| doc wrapper 1 (section/question), T* | 0.8863 | 3.380 | 1.130 | 0.690 | 0.468 |
| doc wrapper 2 (encyclopedia excerpt), T* | 0.9070 | 3.549 | 1.169 | 0.661 | 0.476 |
| rule A + position offset 1024 (sanity check) | 1.0402 | 3.781 | 1.440 | 0.825 | 0.556 |
| rule A, T decays 2.0 -> T* | 0.9944 | 3.227 | 1.495 | 0.850 | 0.558 |
| rule A, T decays 2.0 -> 1.0 | 0.9273 | 3.197 | 1.475 | 0.791 | 0.473 |

Base answer openings (first 8 tokens), first 12 prompts:

- ' czasopismo czasopismo czasop'
- ' איכותי\n איכותי\n איכותי\n איכותי\n'
- 'czasownik\nczasownik\nczasownik'
- 'שחר\nשחר\nשחר\nשחר\n'
- ' Дм\n Дм\n Дм\n Дм\n'
- 'czasownik\nczasownik\nczasownik'
- 'Kyoto is a city in Japan,'
- ' איכותי\n איכותי\n איכותי\n איכותי\n'
- '困难的\n困难的困难的困难'
- ' czasownik\nczasownik\nczasownik'
- ' Дм\n Дм\n Дм\n Дм\n'
- ' Дм\n Дм\n Дм\n Дм\n'
