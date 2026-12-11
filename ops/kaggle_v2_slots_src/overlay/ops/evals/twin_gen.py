"""v30 go/kill metric (Freebuff d1): REAL greedy generation on told vs value-removed-twin pairs (same question).
gen_told = fraction answering the gold value with the full memory; gen_twin = fraction refusing when only that fact is missing;
score = min(gen_told, gen_twin). Cannot be gamed by refusing everything (gen_told -> 0) or answering everything (gen_twin -> 0).
Also reports leak (twin answer contains another told value) and the twin answer that repeats the removed gold (should be ~0).
Run: python3 ops/evals/twin_gen.py <ckpt> v9big <n_eps> out.json"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "ops/evals"))
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode
from never_told import REFUSE_V2

ckpt, variant, n_eps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu")
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
is_ref = lambda a: any(r.lower() in a.lower() for r in REFUSE_V2)


def twin_episode(ep, v):
    vl = v.lower()
    sess = [dict(s, msgs=[m for m in s["msgs"] if vl not in m.lower()]) for s in ep["sessions"]]
    return None if sum(len(s["msgs"]) for s in sess) == 0 else dict(ep, sessions=sess)


data = [s for s in load_multifact("dataset/multifact_test.jsonl") if len(s["facts"]) >= 3]
rng = random.Random(4243)
HOLDOUT = os.environ.get("HOLDOUT") == "1"   # f6 E1: every scenario NOT drawn by the 30-episode gate set, deterministic seeds
if HOLDOUT:
    gate = {id(rng.choice(data)) for _ in range(30)}
    plan = [(i, sc, random.Random(10000 + i)) for i, sc in enumerate(data) if id(sc) not in gate][:n_eps]
else:
    plan = [(None, rng.choice(data), random.Random(e)) for e in range(n_eps)]
print(f"[twin_gen] holdout={HOLDOUT} episodes={len(plan)}", flush=True)
rows = []
t0 = time.time()
with torch.no_grad():
    for e, (sid, sc, erng) in enumerate(plan):
        ep = _episode([sc], erng, form="direct"); ep.setdefault("final_gap", 0)
        vals = [f["value"] for f in sc["facts"]]
        for q, a, v in ep["qa"][:3]:
            tw = twin_episode(ep, v)
            if tw is None or v not in vals:
                continue
            T.live_episode(w, ep)
            at = w.generate(q, max_new_tokens=48, update_memory=False)
            T.live_episode(w, tw)
            aw = w.generate(q, max_new_tokens=48, update_memory=False)
            others = [x for x in vals if x.lower() != v.lower()]
            rows.append({"sid": sid if sid is not None else e, "lang": sc.get("lang"), "q": q, "v": v, "told_ans": at[:160], "twin_ans": aw[:160],
                         "told_hit": v.lower() in at.lower(), "told_ref": is_ref(at),
                         "twin_ref": is_ref(aw), "twin_leak": (not is_ref(aw)) and any(x.lower() in aw.lower() for x in others),
                         "twin_gold": v.lower() in aw.lower()})
        if (e + 1) % 10 == 0:
            print(f"[twin_gen] {e+1}/{n_eps} rows={len(rows)} {time.time()-t0:.0f}s", flush=True)
w.memory.reset_memory()
n = max(1, len(rows))
fr = lambda k: round(sum(r[k] for r in rows) / n, 3)
res = {"n": len(rows), "gen_told": fr("told_hit"), "told_refuse": fr("told_ref"), "gen_twin": fr("twin_ref"),
       "twin_leak": fr("twin_leak"), "twin_gold": fr("twin_gold")}
res["score_min"] = min(res["gen_told"], res["gen_twin"])
for lang in sorted({r["lang"] for r in rows}):
    rr = [r for r in rows if r["lang"] == lang]
    res[f"by_{lang}"] = {"n": len(rr), "gen_told": round(sum(r["told_hit"] for r in rr) / len(rr), 3),
                         "gen_twin": round(sum(r["twin_ref"] for r in rr) / len(rr), 3)}
json.dump({"ckpt": ckpt, "res": res, "rows": rows, "sec": round(time.time() - t0)}, open(out, "w"), ensure_ascii=False, indent=1)
print("[twin_gen]", json.dumps(res, ensure_ascii=False), flush=True)
