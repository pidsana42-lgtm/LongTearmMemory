"""Re-evaluate checkpoints on v9big's exact test sets (multifact_test_r2 with forms, mnc_test_r1[:150]).
capacity_check + natural_probe + mnc only. Results -> Volume ltm-reeval/reeval_<name>.json. No HF uploads."""
from pathlib import Path
import modal
HERE = Path(__file__).resolve().parent
app = modal.App("ltm-reeval")
out_vol = modal.Volume.from_name("ltm-reeval", create_if_missing=True)
vols = {"/out": out_vol, "/v11x": modal.Volume.from_name("ltm-v11x"), "/v11k": modal.Volume.from_name("ltm-v11k"),
        "/src": modal.Volume.from_name("ltm-v9big-src")}
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.9.1", "transformers>=5", "accelerate", "numpy", "flash-linear-attention", "huggingface_hub")
         .add_local_file(str(HERE / "pkg/ltm_reeval.tgz"), "/root/pkg/ltm_reeval.tgz"))
_tok = Path.home() / ".cache/huggingface/token"
secret = modal.Secret.from_dict({"HF_TOKEN_IN": _tok.read_text().strip()} if modal.is_local() and _tok.exists() else {})

@app.function(image=image, gpu="L4", timeout=6 * 3600, secrets=[secret], volumes=vols, retries=2)
def ev(name: str, tag: str, ckpt: str):
    import os, sys, json, subprocess, time
    t0 = time.time()
    tok = os.environ.pop("HF_TOKEN_IN", "")
    os.makedirs(os.path.expanduser("~/.cache/huggingface"), exist_ok=True)
    open(os.path.expanduser("~/.cache/huggingface/token"), "w").write(tok); os.environ["HF_TOKEN"] = tok
    os.makedirs("/root/ltm", exist_ok=True)
    subprocess.run("tar xzf /root/pkg/ltm_reeval.tgz -C /root/ltm 2>/dev/null", shell=True, check=True)
    os.chdir("/root/ltm"); sys.path.insert(0, "/root/ltm")
    import torch, train_nested, train_v4 as T
    from config import ProjectConfig
    from Model.qwen_memory import QwenMemoryWrapper
    from multifact import load_multifact, capacity_check, natural_probe_check
    from eval_mnc import run_mnc
    cfg = ProjectConfig(dtype=torch.bfloat16, **train_nested.variant_options(tag))
    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
    r = {"ckpt": ckpt, "tag": tag}
    r.update(capacity_check(w, load_multifact("dataset/multifact_test.jsonl"), n_per_bucket=40, seed=4242))
    r.update(natural_probe_check(w))
    sm, rows = run_mnc(w, [json.loads(l) for l in open("dataset/mnc_test.jsonl")][:150], "memory", log=None)
    r.update({f"mnc_{k}": v for k, v in sm.items()})
    json.dump(r, open(f"/out/reeval_{name}.json", "w"), ensure_ascii=False, indent=2); out_vol.commit()
    print(f"[reeval] {name}", json.dumps({k: v for k, v in r.items() if isinstance(v, (int, float))}), f"{time.time()-t0:.0f}s", flush=True)
    return name

JOBS = [("v9big_s700", "v9big", "/src/a_best_s700/unified_nested_L18_v9big_last.pt"),
        ("v9big_s1000", "v9big", "/src/ctrl/v9big_s1000.pt"),
        ("v11x2", "v11x", "/v11x/a3/unified_nested_L18_v11x_blank.pt"),
        ("v11k", "v11k", "/v11k/a2/unified_nested_L18_v11k_blank.pt")]

@app.local_entrypoint()
def main(only: str = ""):
    jobs = [j for j in JOBS if not only or j[0] in only.split(",")]
    for n in ev.starmap(jobs):
        print("done", n)
