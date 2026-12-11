"""Memory-dependent fusion eval: score only must_include items that appear in the EARLIER chats / earlier turns
and NOT in the current question (cannot be guessed from general knowledge). Base Qwen (no memory) vs v5b vs v5d2.
Saves every generation for later LLM judging.

  MODAL_PROFILE=... modal run modal_fusion_mem.py --n 100
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

REMOTE = "/root/ltm"
app = modal.App("ltm-fusion-mem")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4.0", "transformers>=5", "accelerate", "numpy", "flash-linear-attention", "huggingface_hub")
    .add_local_dir(str(Path(__file__).resolve().parent), REMOTE,
                   ignore=[".env", ".git", "__pycache__", "checkpoints", "ckpt_backup", "*.pt", "*.safetensors",
                           "hf_release", "results", "dataset/generated_backup_v1", "dataset/generated_hard",
                           "dataset/fusion_rounds", "dataset/long", "dataset/external", "dataset/fusion_train*"])
)
_tok = (Path.home() / ".cache/huggingface/token")
# same object count locally and in the container (the token file only exists locally)
secret = modal.Secret.from_dict({"HF_TOKEN": _tok.read_text().strip()} if modal.is_local() and _tok.exists() else {})


def mem_items(conv: dict, ti: int) -> list:
    prior = " ".join(m for s in conv["memory_sessions"] for m in s if isinstance(m, str))
    prior += " " + " ".join(t["user"] for t in conv["turns"][:ti] if isinstance(t.get("user"), str))
    prior, cur = prior.lower(), (conv["turns"][ti].get("user") or "").lower()
    return [k for k in (conv["turns"][ti].get("must_include") or [])
            if isinstance(k, str) and len(k.strip()) >= 2 and k.lower() in prior and k.lower() not in cur]


def select(n: int, seed: int = 11) -> list:
    import random
    te = [json.loads(l) for l in open(f"{REMOTE}/dataset/fusion_test_all.jsonl", encoding="utf-8")]
    te = [c for c in te if any(mem_items(c, i) for i in range(min(4, len(c["turns"])))
                               if isinstance(c["turns"][i].get("user"), str))]
    random.Random(seed).shuffle(te)
    return te[:n]


@app.function(image=image, gpu="L4", timeout=3 * 3600, secrets=[secret])
def run_model(name: str, n: int) -> dict:
    import os, re, sys, time
    os.chdir(REMOTE); sys.path.insert(0, REMOTE)
    import torch
    from huggingface_hub import hf_hub_download
    from config import ProjectConfig
    from Model.qwen_memory import QwenMemoryWrapper
    from train_nested import variant_options
    import train_nested
    import train_v4 as T
    from eval_nested import _feed
    t0 = time.time()
    if name.startswith("v5d2"):
        ck, variant = hf_hub_download("Jommarn/Qwen3.5-0.8B-NestedMemory-v5d2-wip", "ckpt/unified_nested_L18_v5d_blank.pt", local_dir="/tmp/c"), "v5d"
    else:
        ck, variant = hf_hub_download("Jommarn/Qwen3.5-0.8B-NestedMemory-v5b", "unified_nested_L18_v5b_blank.pt", local_dir="/tmp/c"), "v5b"
    cfg = ProjectConfig(dtype=torch.bfloat16, **variant_options(variant))
    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ck); w.model.eval()
    base = name == "qwen_base"
    train_nested.LoRALinear.enabled = not base
    from eval_fusion_mem import select as sel, run_fusion_mem
    convs = sel(f"{REMOTE}/dataset/fusion_test_all.jsonl", n)
    s, rows = run_fusion_mem(w, convs, base=base, prefix=name.endswith("_prefill"),
                             log=lambda m: print(f"[{name}] {m} t={time.time() - t0:.0f}s", flush=True))
    summ = {"model": name, **s, "sec": round(time.time() - t0)}
    print("[eval]", json.dumps(summ), flush=True)
    return {"summary": summ, "rows": rows}


@app.local_entrypoint()
def main(n: int = 100, models: str = "qwen_base,v5b,v5d2"):
    out = Path("results/fusion_mem"); out.mkdir(parents=True, exist_ok=True)
    calls = [run_model.spawn(m, n) for m in models.split(",")]   # one container per model, in parallel
    res = [c.get() for c in calls]
    summ = {}
    for r in res:
        m = r["summary"]["model"]; summ[m] = r["summary"]
        with open(out / f"generations_{m}.jsonl", "w", encoding="utf-8") as f:
            for row in r["rows"]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / f"summary_{models.replace(',', '_')}.json").write_text(json.dumps(summ, indent=2))
    print("RESULT", json.dumps(summ))
