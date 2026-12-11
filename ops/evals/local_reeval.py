"""Local (MPS) re-eval on v9big's exact test sets — same as ops/reeval/modal_reeval.py (capacity n=40/bucket seed 4242,
natural_probe, mnc_test[:150]). Must run with cwd = ops/localrun (package with md5-verified r2 test files).
Usage: cd ops/localrun && USE_MPS=1 python ../evals/local_reeval.py <ckpt> <variant> <out.json>"""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, capacity_check, natural_probe_check
from eval_mnc import run_mnc

ckpt, variant, out = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.time()
dev = "mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
r = {"ckpt": ckpt, "tag": variant, "device": dev}
r.update(capacity_check(w, load_multifact("dataset/multifact_test.jsonl"), n_per_bucket=40, seed=4242))
json.dump(r, open(out, "w"), ensure_ascii=False, indent=2)
print("[cap]", json.dumps({k: v for k, v in r.items() if isinstance(v, (int, float))}), f"{time.time()-t0:.0f}s", flush=True)
r.update(natural_probe_check(w))
sm, rows = run_mnc(w, [json.loads(l) for l in open("dataset/mnc_test.jsonl")][:150], "memory", log=None)
r.update({f"mnc_{k}": v for k, v in sm.items()})
r["sec"] = round(time.time() - t0)
json.dump(r, open(out, "w"), ensure_ascii=False, indent=2)
print("[reeval]", json.dumps({k: v for k, v in r.items() if isinstance(v, (int, float))}), flush=True)
