# Do fine-tunes of `Qwen/Qwen2.5-0.5B-Instruct` point back to the base?

- usable children: **26**; identity (θ_it alone): **4.18%** rel. error to base
- mean of children: **4.22%**; best θ_it + α·mean δ (oracle α=-0.09): **4.18%**; cos(mean δ, −Δ) = **-0.0105**

| child | ‖θ_j−θ_base‖/‖θ_base‖ | ‖δ_j‖/‖θ‖ | cos(δ_j, −Δ) | best α·δ_j step |
|---|---:|---:|---:|---:|
| `zaydsyed/TactLM-Math-ProcessGRPO-Qwen2.5-0.5B` | 4.18% | 0.03% | 0.0040 | 4.18% |
| `BurnyCoder/novelty-es-qwen2.5-0.5b-reward-only-seed0-gen100` | 4.79% | 2.34% | 0.0000 | 4.18% |
| `Nanthasit/sakthai-context-0.5b-merged-v3` | 4.18% | 0.00% | 0.0000 | 4.18% |
| `BurnyCoder/novelty-es-qwen2.5-0.5b-main-seed0` | 4.31% | 1.02% | 0.0000 | 4.18% |
| `BurnyCoder/novelty-es-qwen2.5-0.5b-main-seed0-gen100` | 4.79% | 2.34% | 0.0000 | 4.18% |
| `BurnyCoder/novelty-es-qwen2.5-0.5b-reward-only-seed0` | 4.31% | 1.02% | 0.0000 | 4.18% |
| `Thox-ai/ThoxEdge-0.5B` | 4.28% | 0.88% | -0.0001 | 4.18% |
| `Ma7ee7/Qwen2.5-0.5b-Next` | 4.19% | 0.10% | -0.0002 | 4.18% |
| `conanWinner/vku-schedule-qwen2.5-0.5b` | 5.23% | 3.14% | -0.0002 | 4.18% |
| `gyanbhambhani/oss-jev-qwen05-decision` | 4.20% | 0.33% | -0.0004 | 4.18% |
| `BRR1154/Qwen2.5-0.5B-PromptBus-v1` | 4.19% | 0.19% | -0.0005 | 4.18% |
| `BRR1154/SLM-TestValidator-v1` | 4.19% | 0.16% | -0.0006 | 4.18% |
| `BRR1154/SLM-LogicStrengthen-v1` | 4.19% | 0.16% | -0.0006 | 4.18% |
| `BRR1154/SLM-LiteratureSurvey-v1` | 4.19% | 0.17% | -0.0006 | 4.18% |
| `BRR1154/SLM-BrowserAgent-v1` | 4.19% | 0.16% | -0.0006 | 4.18% |
| `BRR1154/SLM-DeepResearcher-v1` | 4.19% | 0.16% | -0.0006 | 4.18% |
| `BRR1154/SLM-WebDev-v1` | 4.19% | 0.16% | -0.0006 | 4.18% |
| `BRR1154/SLM-ResourceManager-v1` | 4.19% | 0.16% | -0.0006 | 4.18% |
| `BRR1154/SLM-DataAnalyst-v1` | 4.19% | 0.16% | -0.0006 | 4.18% |
| `BRR1154/SLM-Simulator-v1` | 4.19% | 0.16% | -0.0006 | 4.18% |
| `dwidlee/systemone-lite-0.5b` | 4.19% | 0.23% | -0.0007 | 4.18% |
| `switchboardllm/switchboard-router-0.5b` | 4.22% | 0.57% | -0.0016 | 4.18% |
| `Avicennasis/incorrecter` | 11.79% | 11.01% | -0.0026 | 4.18% |
| `huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3` | 4.26% | 0.79% | -0.0032 | 4.18% |
| `ricemonster/Text-to-CadQuery-Qwen2.5-0.5B` | 5.21% | 3.03% | -0.0186 | 4.18% |
| `ZhishanQ/QuCo-extractor-0.5B` | 4.34% | 0.95% | -0.0515 | 4.18% |
