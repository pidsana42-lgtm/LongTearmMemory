"""f6 E2 + E3 (zero training), held-out scenarios (same plan as twin_gen HOLDOUT=1).
For each told QA (q, a, v) and its value-removed twin memory:
 E2  teacher-forced decision score at the decision slot (first token where the gold answer a and the restate refusal
     target frame+tail diverge):  s = log p(tail token) - log p(value token)   -> AUROC told vs twin, paired P(s_twin > s_told)
 E3  the six L18 abstain features (c1..c6, after squash/cummax, FEAT_PROBE) + p_found at the same slot
     -> per-feature AUROC and 5-fold logistic-regression AUROC on [c1..c6]  (can ANY head on these features separate?)
Run: FEAT_PROBE=1 python3 ops/evals/dec_feat.py <ckpt> v9big <n_eps> out.json"""
import json, os, random, sys, time
os.environ["FEAT_PROBE"] = "1"
sys.path.insert(0, os.getcwd())
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode

ckpt, variant, n_eps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
tok, mems = w.tokenizer, [w.memory] + list(getattr(w, "extra_memories", {}).values())


def prompt_ids(q):
    return tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False), add_special_tokens=False).input_ids


@torch.no_grad()
def read(ids, pos):
    for m in mems:
        m.online_update = False
    lg = w.model(input_ids=torch.tensor([ids], device=dev)).logits[0, pos].float()
    for m in mems:
        m.online_update = True
    pf = w.memory.__dict__.get("_pf_now"); ft = w.memory.__dict__.get("_feats")
    return torch.log_softmax(lg, -1), float(pf[0, pos, 0]), ft[0, pos].tolist()


def twin_episode(ep, v):
    vl = v.lower()
    sess = [dict(s, msgs=[m for m in s["msgs"] if vl not in m.lower()]) for s in ep["sessions"]]
    return None if sum(len(s["msgs"]) for s in sess) == 0 else dict(ep, sessions=sess)


data = [s for s in load_multifact("dataset/multifact_test.jsonl") if len(s["facts"]) >= 3]
rng = random.Random(4243)
gate = {id(rng.choice(data)) for _ in range(30)}
plan = [(i, sc, random.Random(10000 + i)) for i, sc in enumerate(data) if id(sc) not in gate][:n_eps]
rows, t0 = [], time.time()
for e, (sid, sc, erng) in enumerate(plan):
    ep = _episode([sc], erng, form="direct"); ep.setdefault("final_gap", 0)
    vals = [f["value"] for f in sc["facts"]]
    for q, a, v in ep["qa"][:3]:
        tw = twin_episode(ep, v)
        th = any("฀" <= c <= "๿" for c in q)
        rt = T.restate_target(a, v, th)
        if tw is None or v not in vals or rt is None:
            continue
        target, frame = rt
        p = prompt_ids(q)
        a_ids, r_ids = tok(a, add_special_tokens=False).input_ids, tok(target, add_special_tokens=False).input_ids
        c = 0
        while c < min(len(a_ids), len(r_ids)) and a_ids[c] == r_ids[c]:
            c += 1
        if c >= min(len(a_ids), len(r_ids)) or c == 0:
            continue
        ids, pos = p + a_ids[:c], len(p) + c - 1
        row = {"sid": sid, "lang": "th" if th else "en", "q": q, "v": v, "k": c}
        for cond, epc in (("told", ep), ("twin", tw)):
            T.live_episode(w, epc)
            L, pf, ft = read(ids, pos)
            row["s_" + cond] = float(L[r_ids[c]] - L[a_ids[c]])
            row["pf_" + cond], row["f_" + cond] = pf, ft
        rows.append(row)
    if (e + 1) % 20 == 0:
        print(f"[dec_feat] {e+1}/{len(plan)} rows={len(rows)} {time.time()-t0:.0f}s", flush=True)


def auc(pos, neg):
    s = sum((p_ > n_) + 0.5 * (p_ == n_) for p_ in pos for n_ in neg)
    return s / max(1, len(pos) * len(neg))


def cluster_boot(fn, B=1000):
    by = {}
    for r in rows:
        by.setdefault(r["sid"], []).append(r)
    keys, g = list(by), random.Random(0)
    vals_ = sorted(fn([r for k in (g.choice(keys) for _ in keys) for r in by[k]]) for _ in range(B))
    return [round(vals_[int(.025 * B)], 3), round(vals_[int(.975 * B) - 1], 3)]


e2 = lambda rs: auc([r["s_twin"] for r in rs], [r["s_told"] for r in rs])          # higher s = refuse; twin should be higher
pair = lambda rs: sum(r["s_twin"] > r["s_told"] for r in rs) / max(1, len(rs))
res = {"n": len(rows), "n_scen": len({r["sid"] for r in rows}),
       "E2_auroc": round(e2(rows), 3), "E2_auroc_ci": cluster_boot(e2),
       "E2_paired": round(pair(rows), 3), "E2_paired_ci": cluster_boot(pair),
       "pf_auroc_found": round(auc([r["pf_told"] for r in rows], [r["pf_twin"] for r in rows]), 3),
       "pf_told": round(sum(r["pf_told"] for r in rows) / max(1, len(rows)), 3),
       "pf_twin": round(sum(r["pf_twin"] for r in rows) / max(1, len(rows)), 3)}
for lang in ("th", "en"):
    rr = [r for r in rows if r["lang"] == lang]
    res["E2_auroc_" + lang] = round(e2(rr), 3) if rr else None
names = ["c1_yfast", "c2_hread", "c3", "c4", "c5_slot", "c6_ymed"]
res["E3_feat_auroc"] = {nm: round(max(a_, 1 - a_), 3) for j, nm in enumerate(names)
                        for a_ in [auc([r["f_told"][j] for r in rows], [r["f_twin"][j] for r in rows])]}
# 5-fold logistic regression on the 6 features, folds split by scenario (no leakage)
X = torch.tensor([r["f_told"] for r in rows] + [r["f_twin"] for r in rows])
y = torch.tensor([1.0] * len(rows) + [0.0] * len(rows))
sid = [r["sid"] for r in rows] * 2
scen = sorted(set(sid)); random.Random(1).shuffle(scen); fold = {s_: i % 5 for i, s_ in enumerate(scen)}
scores = torch.zeros(len(y))
for f in range(5):
    tr = torch.tensor([fold[s_] != f for s_ in sid]); te = ~tr
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Wt = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([Wt, b], max_iter=200)
    def clo():
        opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(((X[tr] - mu) / sd) @ Wt + b, y[tr]) + 1e-3 * Wt.pow(2).sum(); l.backward(); return l
    opt.step(clo)
    with torch.no_grad():
        scores[te] = ((X[te] - mu) / sd) @ Wt + b
res["E3_logreg_auroc_5fold"] = round(auc(scores[y == 1].tolist(), scores[y == 0].tolist()), 3)
json.dump({"ckpt": ckpt, "res": res, "rows": rows, "sec": round(time.time() - t0)}, open(out, "w"), ensure_ascii=False, indent=1)
print("[dec_feat]", json.dumps(res, ensure_ascii=False), flush=True)
