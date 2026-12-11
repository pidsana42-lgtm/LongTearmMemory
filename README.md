# LongTearmMemory

Research code and notes from an independent project by **Pornsiri Thabunsri** (Thailand) · ORCID [0009-0007-4565-6221](https://orcid.org/0009-0007-4565-6221).

The repository holds two research tracks:

| Track | Question | Where |
|---|---|---|
| **1. In-layer long-term memory** | Can a small LM (Qwen3.5-0.8B) store user facts in a fixed-size memory module inside its layers, and recall them across sessions? | `Model/`, `train_*.py`, `dataset/` |
| **2. Undoing post-training** | Given only public releases (instruct, fine-tunes, siblings), how much of a hidden *base* model can be recovered, without reading the base weights and without re-training? | `ops/revert/` |

> Status: research code. It was written quickly across many experiments, so expect hard-coded paths and one-off scripts. Numbers in the papers come from the logs and JSON files in this repository.

---

## Papers

Paper text is not included in this repository; it contains the code and result files behind:

- *Bound but Not Known: Diagnosing Recall, Abstention and Capacity in a Fixed-Size In-Layer Memory for a Small Language Model* (Track 1)
- *When Can Post-Training Be Undone? Dense Deltas, Two-Bit Side Files, and Single-Axis Behavioral Restoration* (Track 2)
- *Finding a Hidden Base: Recovering Pretrained Weights and Distributions from Public Releases* (Track 2)

---

## Repository map

```
.
├── Model/                 # Track 1 architecture: memory modules + Qwen wrapper
│   ├── nested_memory.py   #   current nested / slot memory
│   ├── qwen_memory.py     #   inserts memory into Qwen layers
│   ├── gated_memory.py    #   GatedSlotMemory + sleep loss (early version)
│   └── life_memory_moe.py #   3-level routed slot experts (early version)
├── config.py              # model name, device, hyper-parameters
├── train_nested.py        # main trainer for nested memory (Track 1)
├── train_v4.py            # large multi-arm trainer used for v4..v30 runs
├── train.py / train_v3.py / train_rl.py   # earlier trainers
├── eval_*.py              # evaluation scripts (nested, OOD, fusion, MNC, chat return)
├── multifact.py, personal_facts.py, assistant_facts.py   # synthetic fact generators
├── modal_*.py, colab_*.py # remote job launchers (Modal / Colab)
├── dataset/               # synthetic life timelines, multi-fact dialogs, schema + validator
├── results/               # Track 1 result JSON / markdown
├── handoff/               # notes exchanged between AI assistants working on the project
├── agy_lab/ xling_lab/ emotion_lab/ labs_deepseek_toy/   # side studies by other agents
├── tools/                 # small init helpers
└── ops/                   # run logs, probes, evaluations, Kaggle/Colab/Lightning job code
    ├── evals/             # evaluation outputs per run
    ├── kbench/            # benchmark harness
    ├── kaggle_*/ colab_*/ lightning_*/   # job code for each training run
    ├── probe_*.py, ablate_*.py           # Track 1 diagnostics
    ├── *_REPORT_TH.md, final_summary.md  # run reports (Thai)
    └── revert/            # >>> Track 2 (see ops/revert/README.md)
```

Model weights, checkpoints, large datasets and third-party data are **not** in git (see `.gitignore`). Weights live on Hugging Face.

## Quick start (Track 1)

```bash
pip install -r requirements.txt
python3 -m dataset.generator          # build a sample synthetic dataset
python3 -m Model.life_memory_moe      # forward-pass smoke test of the memory module
```

## Quick start (Track 2)

See [`ops/revert/README.md`](ops/revert/README.md).

---

## Language note

The READMEs are in English. Detailed run logs (`ops/revert/REPORT_TH.md`, `ops/*_REPORT_TH.md`, `handoff/`) are in Thai.
