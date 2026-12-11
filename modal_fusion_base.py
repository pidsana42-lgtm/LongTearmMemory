"""Fusion no-memory baselines on Modal (same 40 test conversations as the v5b / v5d2 eval).

  modal run --env main modal_fusion_base.py    (profile chosen via MODAL_PROFILE)
qwen_base_nomem : original Qwen (memory bypassed), nothing remembered
v5b_empty_memory: v5b with an empty memory (no earlier chats fed)
"""
from __future__ import annotations

from pathlib import Path

import modal

REMOTE = "/root/ltm"
app = modal.App("ltm-fusion-baseline")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4.0", "transformers>=5", "accelerate", "numpy", "flash-linear-attention", "huggingface_hub")
    .add_local_dir(str(Path(__file__).resolve().parent), REMOTE,
                   ignore=[".env", ".git", "__pycache__", "checkpoints", "ckpt_backup", "*.pt", "*.safetensors",
                           "hf_release", "results", "dataset/generated_backup_v1", "dataset/generated_hard",
                           "dataset/fusion_rounds", "dataset/long", "dataset/external", "dataset/fusion_train*"])
)


@app.function(image=image, gpu="L4", timeout=3600)
def baseline(n: int = 40) -> dict:
    import json, os, random, re, sys, time
    os.chdir(REMOTE); sys.path.insert(0, REMOTE)
    import torch
    from huggingface_hub import hf_hub_download
    from config import ProjectConfig
    from Model.qwen_memory import QwenMemoryWrapper
    from train_nested import variant_options
    import train_nested
    import train_v4 as T
    t0 = time.time()
    init = hf_hub_download("Jommarn/Qwen3.5-0.8B-NestedMemory-v5b", "unified_nested_L18_v5b_blank.pt", local_dir="/tmp/init")
    te = T.load_fusion("dataset/fusion_test_all.jsonl")
    random.Random(7).shuffle(te)
    te = te[:n]
    cfg = ProjectConfig(dtype=torch.bfloat16, **variant_options("v5b"))
    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, init); w.model.eval()

    def run(bypass: bool) -> dict:
        inc = tot = viol = 0
        for conv in te:
            w.memory.reset_memory()
            for t in conv["turns"][:4]:
                if not isinstance(t.get("user"), str):
                    break
                w.bypass_memory = bypass
                ans = w.generate(t["user"], max_new_tokens=96, update_memory=False)
                full = (getattr(w, "last_think", "") + " " + ans).lower()
                items = [k for k in (t.get("must_include") or []) if isinstance(k, str) and k.strip()]
                if items:
                    tot += 1
                    inc += int(any(k.lower() in full for k in items))
                for k in t.get("must_avoid") or []:
                    if isinstance(k, str) and len(k) > 2 and re.search(r"(?<![\w])" + re.escape(k.lower()) + r"(?![\w])", ans.lower()):
                        viol += 1
                        break
        w.bypass_memory = False
        return {"fusion_inc": round(inc / max(1, tot), 3), "fusion_avoid": round(viol / max(1, tot), 3), "n_turns": tot}

    out = {}
    train_nested.LoRALinear.enabled = False
    out["qwen_base_nomem"] = run(True); print("[eval] qwen_base_nomem", out["qwen_base_nomem"], flush=True)
    train_nested.LoRALinear.enabled = True
    out["v5b_empty_memory"] = run(False); print("[eval] v5b_empty_memory", out["v5b_empty_memory"], flush=True)
    out["sec"] = round(time.time() - t0)
    return out


@app.local_entrypoint()
def main(n: int = 40):
    import json
    r = baseline.remote(n)
    Path("results").mkdir(exist_ok=True)
    Path("results/fusion_baseline_nomem.json").write_text(json.dumps(r, indent=2))
    print("RESULT", json.dumps(r))
