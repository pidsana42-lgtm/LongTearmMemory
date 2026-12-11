import os, sys, random, json
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "ops/evals")
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode
cfg = ProjectConfig(dtype=torch.float32, device="mps", **train_nested.variant_options("v9big"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, sys.argv[1]); w.model.eval()
m = w.memory
C = {}
orig = m.forward
def fw(h):
    out = orig(h)
    return out
data = load_multifact("dataset/multifact_test.jsonl"); rng = random.Random(1)
th = [s for s in data if s.get("lang") == "th"] or data
for i in range(3):
    a, b = rng.sample(th, 2)
    ep = _episode([a], random.Random(i))
    with torch.no_grad():
        T.live_episode(w, ep)
        print("G_fam tr", float(m.G_fam.diagonal().sum()), "M norm", float(m.M.norm()), flush=True)
        for tag, q in (("told", ep["qa"][0][0]), ("never", b["facts"][0]["question"])):
            m.__dict__.pop("_pf_now", None)
            w.generate(q, max_new_tokens=1, update_memory=False)
            print(tag, q[:40], "pf", float(m.__dict__["_pf_now"][0, -1, 0]) if "_pf_now" in m.__dict__ else None, flush=True)
