"""Length/capacity sweep for the memory model (see length_sweep_common). The conversation is ONLY written to the
fixed-size memory; questions are asked with an empty context.
Run: python3 ops/evals/length_sweep_mem.py <ckpt> v9big out.json [Ks comma]"""
import json, os, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "ops/evals"))
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from never_told import REFUSE_V2
from length_sweep_common import build, KS

ckpt, variant, out = sys.argv[1], sys.argv[2], sys.argv[3]
ks = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else KS
dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
is_ref = lambda a: any(r.lower() in a.lower() for r in REFUSE_V2)
rows, t0 = [], time.time()
with torch.no_grad():
    for E in build(ks):
        T.live_episode(w, E["ep"])
        for q, a, v, pos in E["told"]:
            ans = w.generate(q, max_new_tokens=40, update_memory=False)
            rows.append({"K": E["K"], "e": E["e"], "lang": E["lang"], "n_facts": E["n_facts"], "kind": "told", "pos": pos,
                         "hit": v.lower() in ans.lower(), "ref": is_ref(ans), "ans": ans[:120], "v": v})
        for q, v in E["never"]:
            ans = w.generate(q, max_new_tokens=40, update_memory=False)
            rows.append({"K": E["K"], "e": E["e"], "lang": E["lang"], "n_facts": E["n_facts"], "kind": "never",
                         "ref": is_ref(ans), "ans": ans[:120]})
        print(f"[lsweep] K={E['K']} e={E['e']} facts={E['n_facts']} msgs={E['n_msgs']} {time.time()-t0:.0f}s", flush=True)
res = {}
for K in sorted({r["K"] for r in rows}):
    t = [r for r in rows if r["K"] == K and r["kind"] == "told"]; n_ = [r for r in rows if r["K"] == K and r["kind"] == "never"]
    old = [r for r in t if r["pos"] == 0]; new = [r for r in t if r["pos"] == K - 1]
    res[K] = {"n_told": len(t), "recall": round(sum(r["hit"] for r in t) / max(1, len(t)), 3),
              "told_refuse": round(sum(r["ref"] for r in t) / max(1, len(t)), 3),
              "never_refuse": round(sum(r["ref"] for r in n_) / max(1, len(n_)), 3),
              "recall_oldest": round(sum(r["hit"] for r in old) / max(1, len(old)), 3) if old else None,
              "recall_newest": round(sum(r["hit"] for r in new) / max(1, len(new)), 3) if new else None,
              "mean_facts": round(sum(r["n_facts"] for r in t) / max(1, len(t)), 1)}
json.dump({"ckpt": ckpt, "res": res, "rows": rows, "sec": round(time.time() - t0)}, open(out, "w"), ensure_ascii=False, indent=1)
print("[lsweep]", json.dumps(res), flush=True)
