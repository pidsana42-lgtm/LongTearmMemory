---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
tags: [memory, long-term-memory, abstention, interpretability, qwen3.5]
---
# LongTearmMemory checkpoints (research archive)

Checkpoints for the paper **"Bound but Not Known: Diagnosing Recall, Abstention and Capacity in a Fixed-Size In-Layer
Memory for a Small Language Model"** (Pornsiri Thabunsri, independent researcher). Qwen3.5-0.8B with fixed-size in-layer
memory modules (layers 12/18/22). **Research artifacts only**: the memory saturates after a few dozen facts and the model
is not a production assistant.

**Paper (preprint, Zenodo):** https://doi.org/10.5281/zenodo.24866763

```bibtex
@misc{thabunsri2026bound,
  title     = {Bound but Not Known: Diagnosing Recall, Abstention and Capacity in a Fixed-Size In-Layer Memory for a Small Language Model},
  author    = {Thabunsri, Pornsiri},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24866763},
  url       = {https://doi.org/10.5281/zenodo.24866763}
}
```

Each `.pt` is a PyTorch state dict for the project's `QwenMemoryWrapper` (code: LongTearmMemory repo, `Model/`,
`train_nested.py`, `train_v4.py`). Load with `train_v4.load_resized(wrapper, path)` after building
`ProjectConfig(**train_nested.variant_options(<variant>))`. Files ending in `_mem.pt` hold memory-module weights only.

## Environment flags needed at load/eval time
| checkpoints | flags |
|---|---|
| v9big-family (v9big ... v18) | variant `v9big` |
| v19c and later | `SEM_WRITE=pool SEM_RLS=1 SEM_LAYER=21` |
| v20c2, v21a and later | `MEM_ABSTAIN=carbon` (v21a+: also `CONF_FEAT=bounded CONF_BIAS=0.5`) |
| v20m2 | `MEM_ABSTAIN=gate` |
| v31a, v31b (head retrain) | additionally `CONF_X_OFF=1` |
| all | `SLOT_TOPK=2 SLOT_TAU=0.25 SLOT_TEMP=15` |

## Paper checkpoints (held-out 438 told/twin pairs, fp32)
| file | name in paper | recall | false refusal | twin refusal | leak | d' |
|---|---|---|---|---|---|---|
| `v21a/unified_nested_L18_v21a_blank.pt` | base | .470 | .272 | .477 | .187 | .55 |
| `v30e/v30e_s50.pt` | double twins | .329 | .523 | .838 | .075 | .93 |
| `v30f/v30f_s50.pt` | single twin | .402 | .400 | .785 | .096 | 1.05 |
| `v30g/v30g_s100.pt` | balanced twins | .516 | .210 | .596 | .174 | 1.05 |
| `v31a/v31a_head_seed{7,11,12}.pt` | head retrain (head AUROC .892/.894/.893) | .427 | .247 | .537 | .059 | .78 |
| `v31b/v31b_s100.pt` | head retrain + LoRA | .534 | .100 | .527 | .089 | 1.35 |
| `v32a/v32a_s100.pt` | capacity pilot (16-40-fact episodes) | .461 | .290 | .653 | .144 | ~.95 |

## Archive (development history, `archive/`)
See `MANIFEST.json` for every file with its original path, size, description and load flags. Lineage:
v3/v4 (single L18 memory) → v5e (second layer, multi-fact curriculum) → v6–v7 (fact writes, GDN-2, looped; dropped) →
v8 (JEPA read loss) → v9big (d_mem 512, L12/18/22) → v13b/c (+LoRA 6–23) → v18 (key–query alignment) → v19c (semantic
write + ridge store) → v20/v21a (abstain head) → v26a/v27 → v30 (restate-then-decide, twins) → v31 (head repair) → v32a.
`studio/` holds every remaining training checkpoint from the final Lightning runs, at its original relative path.

## Data
All training data are synthetic (LLM-generated dialogues over programmatic facts); no real user data.
