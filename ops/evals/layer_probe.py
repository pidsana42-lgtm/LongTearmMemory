"""f3 ALL-LAYER probe (L12 / L18 / L22), zero training.  For told questions, in two memory conditions that differ ONLY in
memory content (same question text):
   told : the full episode was told
   twin : the same episode with every message containing the gold value removed  (Fable's value-removed twin)
Per layer, at the decision token (last prompt token):
   pf        : p_found (carbon abstain head)                 -> AUC told vs twin  (does the gate know the fact is there?)
   g_read    : read gate
   delta     : |out_h - h| / |h|  (how much the layer changes the residual)
   readout   : rank of gold among the episode's told values by cos(y, JEPA target of value) for y = fast / slot / sum
               (does the layer's read POINT AT the right value?)       [told condition]
Decision (whole model): lo = sum logp(first K tokens of gold answer) - sum logp(first K tokens of refusal)
   -> AUC told vs twin, mean lo per condition (calibration: where is the threshold?)
Ablation: the same lo with ONE layer's memory output removed (identity hook), both conditions -> each layer's role.
Run: LAYER_PROBE=1 python3 ops/evals/layer_probe.py <ckpt> v9big <n_eps> out.json"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd())
os.environ["LAYER_PROBE"] = "1"
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode
from train import encode_qa
import torch.nn.functional as F

ckpt, variant, n_eps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
K = 3
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu")
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
tok = w.tokenizer
layer_ids = [w.hook_layer_idx] + [int(li) for li in getattr(w, "extra_memories", {})]   # same order as _value_targets
mems = [w.memory] + [w.extra_memories[li] for li in getattr(w, "extra_memories", {})]
names = [f"L{li}" for li in layer_ids]
print("layers", names, flush=True)

ABL = {"off": None}
DELTA = {}
for n, m in zip(names, mems):
    def hk(mod, a, o, n=n):
        h = a[0]
        if o.shape[1] > 1:
            DELTA[n] = float((o[0, -1].float() - h[0, -1].float()).norm() / (h[0, -1].float().norm() + 1e-6))
        return h if ABL["off"] == n else o
    m.register_forward_hook(hk)

REF_TH, REF_EN = "คุณยังไม่ได้บอกเรื่องนี้กับผมเลยครับ", "You never told me that."


def set_online(f):
    for m in mems:
        m.online_update = f


@torch.no_grad()
def score(q, a):
    ids, lbl = encode_qa(tok, q, a, dev)
    lg = w.model(input_ids=ids).logits[0, :-1].float()
    tgt = lbl[0, 1:]
    pos = (tgt != -100).nonzero()[:, 0][:K]
    return float(torch.log_softmax(lg[pos], -1).gather(-1, tgt[pos][:, None]).sum())


@torch.no_grad()
def decision(q, a):
    set_online(False)
    r = REF_TH if any("฀" <= c <= "๿" for c in q) else REF_EN
    lo = score(q, a) - score(q, r)
    set_online(True)
    return lo


@torch.no_grad()
def layer_stats(q):
    set_online(False)
    ids = tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False), add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    w.model(input_ids=ids)
    set_online(True)
    st = {}
    for n, m in zip(names, mems):
        lp = m.__dict__.get("_lp") or {}
        pf = m.__dict__.get("_pf_now")
        st[n] = {"pf": float(pf[0, -1, 0]) if pf is not None else None, "g_read": lp.get("g_read"), "delta": DELTA.get(n),
                 "y_fast": lp.get("y_fast"), "y_med": lp.get("y_med")}
    return st


TGT = {}
def targets(v):
    if v not in TGT:
        with torch.no_grad():
            TGT[v] = [t.float() for t in T._value_targets(w, v, dev)]
    return TGT[v]


def rank(scores, gold):
    order = sorted(range(len(scores)), key=lambda i: -scores[i]); return order.index(gold) + 1


def twin_episode(ep, v):
    vl = v.lower()
    sess = [dict(s, msgs=[m for m in s["msgs"] if vl not in m.lower()]) for s in ep["sessions"]]
    if sum(len(s["msgs"]) for s in sess) == 0:
        return None
    return dict(ep, sessions=sess)


data = [s for s in load_multifact("dataset/multifact_test.jsonl") if len(s["facts"]) >= 3]
rng = random.Random(4243)
rows = []
t0 = time.time()
for e in range(n_eps):
    sc = rng.choice(data)
    ep = _episode([sc], random.Random(e), form="direct")
    ep.setdefault("final_gap", 0)
    vals = [f["value"] for f in sc["facts"]]
    for q, a, v in ep["qa"][:3]:
        if v not in vals or v not in a:
            continue
        tw = twin_episode(ep, v)
        if tw is None:
            continue
        row = {"lang": sc.get("lang"), "q": q, "v": v, "n_facts": len(vals)}
        for cond, epc in (("told", ep), ("twin", tw)):
            T.live_episode(w, epc)
            st = layer_stats(q)
            row[cond] = {"lo": decision(q, a), "layers": {}}
            for li, n in enumerate(names):
                s = st[n]
                d = {"pf": s["pf"], "g_read": s["g_read"], "delta": s["delta"]}
                if cond == "told":
                    for kind in ("fast", "med", "sum"):
                        y = s["y_fast"] if kind == "fast" else s["y_med"] if kind == "med" else (s["y_fast"] + s["y_med"])
                        if y is None or float(y.norm()) < 1e-8:
                            d["rank_" + kind] = None; continue
                        yn = F.normalize(y, dim=-1)
                        d["rank_" + kind] = rank([float(yn @ targets(x)[li]) for x in vals], vals.index(v))
                row[cond]["layers"][n] = d
            for n in names:   # ablate one layer's memory output
                ABL["off"] = n
                T.live_episode(w, epc)
                row[cond]["abl_" + n] = decision(q, a)
                ABL["off"] = None
        rows.append(row)
    if (e + 1) % 5 == 0:
        print(f"[layer] {e+1}/{n_eps} rows={len(rows)} {time.time()-t0:.0f}s", flush=True)
w.memory.reset_memory()


def auc(pos, neg):
    pos = [x for x in pos if x is not None]; neg = [x for x in neg if x is not None]
    if not pos or not neg:
        return None
    s = sum((p > n_) + 0.5 * (p == n_) for p in pos for n_ in neg)
    return round(s / (len(pos) * len(neg)), 3)


mean = lambda xs: round(sum(x for x in xs if x is not None) / max(1, sum(x is not None for x in xs)), 3)
res = {"n": len(rows), "mean_facts": mean([r["n_facts"] for r in rows]),
       "decision": {"auc_told_vs_twin": auc([r["told"]["lo"] for r in rows], [r["twin"]["lo"] for r in rows]),
                    "lo_told": mean([r["told"]["lo"] for r in rows]), "lo_twin": mean([r["twin"]["lo"] for r in rows]),
                    "frac_answer_told": mean([r["told"]["lo"] > 0 for r in rows]),
                    "frac_answer_twin": mean([r["twin"]["lo"] > 0 for r in rows])}}
for n in names:
    L = lambda c, k: [r[c]["layers"][n][k] for r in rows]
    d = {"pf_told": mean(L("told", "pf")), "pf_twin": mean(L("twin", "pf")), "auc_pf": auc(L("told", "pf"), L("twin", "pf")),
         "g_read_told": mean(L("told", "g_read")), "delta_told": mean(L("told", "delta")), "delta_twin": mean(L("twin", "delta")),
         "chance_top1": mean([1 / r["n_facts"] for r in rows])}
    for kind in ("fast", "med", "sum"):
        rk = [x for x in L("told", "rank_" + kind) if x is not None]
        d["top1_" + kind] = mean([x == 1 for x in rk]) if rk else None
        d["mrr_" + kind] = mean([1 / x for x in rk]) if rk else None
    d["ablate_lo_told"] = mean([r["told"]["abl_" + n] for r in rows])
    d["ablate_lo_twin"] = mean([r["twin"]["abl_" + n] for r in rows])
    d["ablate_auc"] = auc([r["told"]["abl_" + n] for r in rows], [r["twin"]["abl_" + n] for r in rows])
    res[n] = d
for lang in sorted({r["lang"] for r in rows}):
    rr = [r for r in rows if r["lang"] == lang]
    res["by_lang_" + str(lang)] = {"n": len(rr), "auc": auc([r["told"]["lo"] for r in rr], [r["twin"]["lo"] for r in rr]),
                                   "lo_told": mean([r["told"]["lo"] for r in rr]), "lo_twin": mean([r["twin"]["lo"] for r in rr])}


def strip(r):
    for c in ("told", "twin"):
        for d in r[c]["layers"].values():
            d.pop("y_fast", None); d.pop("y_med", None)
    return r


json.dump({"ckpt": ckpt, "res": res, "rows": [strip(r) for r in rows], "sec": round(time.time() - t0)}, open(out, "w"),
          ensure_ascii=False, indent=2)
for k, v in res.items():
    print("[layer]", k, json.dumps(v, ensure_ascii=False), flush=True)
