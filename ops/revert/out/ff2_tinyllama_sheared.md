# Family-free reversion: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` + other vendor `princeton-nlp/Sheared-LLaMA-1.3B`

rel ‖Δ‖/‖θ_base‖ = 0.0132; early-exit layers [11, 16, 19] of 22.  Knobs chosen by wikitext-2 val PPL (no base).

| method | pick (PPL) | sel PPL | test KL | chat KL | oracle-best test / chat |
|---|---|---:|---:|---:|---|
| IT as is | – | 10.30 | 0.0546 | 2.0803 | – |
| other vendor alone | – | – | 0.2920 | 0.0532 | – |
| **temp** | template λ=0 | 10.30 | **0.0546** | 2.2890 | template λ=0: 0.0546 / temp T=1.5: 1.6188 |
| **template** | template λ=0 | 10.30 | **0.0546** | 2.2890 | template λ=0: 0.0546 / template λ=0: 2.2890 |
| **early** | early k=11 γ=0 | 10.30 | **0.0546** | 2.0803 | early k=11 γ=0: 0.0546 / early k=16 γ=0.5: 1.2279 |
| **other** | other γ=0.5 | 9.62 | **0.0894** | 0.3640 | other γ=0.1: 0.0485 / other γ=0.9: 0.0546 |
| base (oracle) | – | – | 0 | 0 | test PPL 15.38 |
