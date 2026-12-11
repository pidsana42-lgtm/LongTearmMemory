"""v5d on a Colab GPU: continue v5b with the multi-turn memory+knowledge fusion data (think-recall format).

Runs ON the Colab VM (started in the background by colab_launch.sh). Every check: log + best checkpoint are pushed
to the private HF repo Jommarn/Qwen3.5-0.8B-NestedMemory-v5d-wip, so a dropped Colab session loses nothing.
Final eval (v5b baseline and v5d): held-out suites, chat come-back, fusion multi-turn test, long-lives test.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/ltm")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
REPO = os.environ.get("V5D_REPO", "Jommarn/Qwen3.5-0.8B-NestedMemory-v5d-wip")
CK = ROOT / "ckpt"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)


def push(paths):
    from huggingface_hub import HfApi
    api = HfApi()
    try:
        api.create_repo(REPO, private=True, exist_ok=True)
        for p in paths:
            p = Path(p)
            if p.exists():
                api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{p.parent.name}/{p.name}", repo_id=REPO)
        print("[push] ok", [Path(p).name for p in paths], flush=True)
    except Exception as e:
        print("[push] failed", type(e).__name__, str(e)[:200], flush=True)


def main(steps: int = 3000, lr: float = 3e-4):
    from huggingface_hub import hf_hub_download
    from train_v4 import train_v4
    init = hf_hub_download("Jommarn/Qwen3.5-0.8B-NestedMemory-v5b", "unified_nested_L18_v5b_blank.pt", local_dir=str(ROOT / "init"))
    log = RES / "train_log_v5d.json"
    best = CK / "unified_nested_L18_v5d_blank.pt"
    t0 = time.time()
    train_v4("v5d", init_ckpt=init, out_dir=str(CK), steps=steps, eval_every=500, lr=lr, log_path=str(log),
             commit=lambda: push([log, best]), mix_general=0.4,
             mix_personal=float(os.environ.get("MIX_PERSONAL", 0.15)), mix_assistant=float(os.environ.get("MIX_ASSISTANT", 0.15)),
             mix_fusion=float(os.environ.get("MIX_FUSION", 0.4)), fusion_train="dataset/fusion_train_all.jsonl", fusion_test="dataset/fusion_test_all.jsonl",
             check_n=8, chat_n=6, fusion_n=8, first_check=False,   # v5b baseline is measured in final_eval
             progress=lambda: push([log, ROOT / "train.log"]), progress_every=250)   # small checks only pick the best ckpt; the full eval runs at the end
    print(f"[train] done in {time.time() - t0:.0f}s", flush=True)
    final_eval(init, best)


def final_eval(init, best):
    import torch
    from config import ProjectConfig
    from Model.qwen_memory import QwenMemoryWrapper
    from train_nested import variant_options
    import train_v4 as T
    from personal_facts import ValuePools
    te = T.load_fusion("dataset/fusion_test_all.jsonl")
    out = {}
    for name, ck, variant in (("v5b", init, "v5b"), ("v5d", best, "v5d")):
        if not Path(ck).exists():
            continue
        cfg = ProjectConfig(dtype=torch.bfloat16, **variant_options(variant))
        w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
        T.load_resized(w, str(ck))
        w.model.eval()
        r = {"heldout": T.heldout_check(w, T.Pools("test"), n=60, seed=4242, V=ValuePools("test"), assistant=True)}
        r["heldout"].pop("samples", None)
        r["chat"] = T.chat_check(w, n=40)
        r["fusion"] = T.fusion_check(w, te, n=len(te), max_turns=4)
        out[name] = r
        print("[eval]", name, json.dumps({k: v for k, v in r.items()}, ensure_ascii=False)[:1500], flush=True)
        del w
        torch.cuda.empty_cache()
    f = RES / "eval_v5d_vs_v5b.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    push([f])
    open(ROOT / "JOB_DONE", "w").write("ok")


if __name__ == "__main__":
    main(*(int(a) if i == 0 else float(a) for i, a in enumerate(sys.argv[1:])))
