"""Logit lens over ALL decoder layers (zero training). Where does the right answer appear, and where is it lost?
For each told question (answer a contains value v), two memory conditions differing only in memory content:
   told : full episode told          twin : same episode with every message containing v removed
(1) DECISION lens at the first token where the gold answer and the refusal diverge (after their shared prefix):
    d_l = logp_l(answer token) - logp_l(refusal token) for every layer l (final norm + lm_head on h_l)
    -> per layer: mean d (told / twin) and AUC told-vs-twin   (where does "fact present" turn into "answer"?)
(2) VALUE lens (told only), teacher-forced up to the value inside the gold answer:
    rank of v's first token among the first tokens of all told values (distinct first tokens only)
    -> per layer top1 / MRR vs chance                          (where does the RIGHT value win over the other told values?)
Run: python3 ops/evals/logit_lens.py <ckpt> v9big <n_eps> out.json"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd())
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode

ckpt, variant, n_eps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu")
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
tok = w.tokenizer
base = w.model.model
NORM, HEAD = base.norm, w.model.lm_head
mems = [w.memory] + list(getattr(w, "extra_memories", {}).values())
NL = len(base.layers)
mem_layers = [w.hook_layer_idx] + [int(li) for li in getattr(w, "extra_memories", {})]
print("layers", NL, "memory at", mem_layers, flush=True)
REF_TH, REF_EN = "คุณยังไม่ได้บอกเรื่องนี้กับผมเลยครับ", "You never told me that."


def prompt_ids(q):
    return tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False), add_special_tokens=False).input_ids


@torch.no_grad()
def lens(ids, pos):
    """log-softmax over vocab at position pos for every layer output (index 1..NL of hidden_states)."""
    for m in mems:
        m.online_update = False
    hs = w.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True).hidden_states
    for m in mems:
        m.online_update = True
    H = torch.stack([hs[l + 1][0, pos] for l in range(NL)]).float()
    return torch.log_softmax(HEAD(NORM(H.to(hs[0].dtype))).float(), -1)   # (NL, V)


def twin_episode(ep, v):
    vl = v.lower()
    sess = [dict(s, msgs=[m for m in s["msgs"] if vl not in m.lower()]) for s in ep["sessions"]]
    return None if sum(len(s["msgs"]) for s in sess) == 0 else dict(ep, sessions=sess)


def first_tok(text):
    t = tok(text, add_special_tokens=False).input_ids
    return t[0] if t else None


data = [s for s in load_multifact("dataset/multifact_test.jsonl") if len(s["facts"]) >= 3]
rng = random.Random(4243)
rows = []
t0 = time.time()
for e in range(n_eps):
    sc = rng.choice(data)
    ep = _episode([sc], random.Random(e), form="direct"); ep.setdefault("final_gap", 0)
    vals = [f["value"] for f in sc["facts"]]
    for q, a, v in ep["qa"][:3]:
        if v not in vals or v not in a:
            continue
        tw = twin_episode(ep, v)
        if tw is None:
            continue
        th = any("฀" <= c <= "๿" for c in q)
        p = prompt_ids(q)
        a_ids = tok(a, add_special_tokens=False).input_ids
        r_ids = tok(REF_TH if th else REF_EN, add_special_tokens=False).input_ids
        c = 0
        while c < min(len(a_ids), len(r_ids)) and a_ids[c] == r_ids[c]:
            c += 1
        if c >= min(len(a_ids), len(r_ids)):
            continue
        dec_ids = p + a_ids[:c] + [a_ids[c]]
        dpos = len(p) + c - 1
        # value lens: teacher-force the answer up to the value
        vstart = a.find(v)
        pre_ids = tok(a[:vstart], add_special_tokens=False).input_ids if vstart > 0 else []
        full_g = tok(a[:vstart] + v, add_special_tokens=False).input_ids
        k = 0
        while k < min(len(full_g), len(pre_ids)) and full_g[k] == pre_ids[k]:
            k += 1                                   # first token that belongs to the value (prefix may merge at the boundary)
        cand = {}
        if 0 < vstart and k < len(full_g):
            for x in vals:
                fx = tok(a[:vstart] + x, add_special_tokens=False).input_ids
                if len(fx) > k and fx[:k] == full_g[:k]:
                    cand.setdefault(fx[k], x)
        gold_ft = full_g[k] if (k < len(full_g) and cand.get(full_g[k]) == v) else None
        row = {"lang": "th" if th else "en", "q": q, "v": v, "n_vals": len(cand)}
        for cond, epc in (("told", ep), ("twin", tw), ("empty", None)):
            if epc is None:
                for m_ in mems:
                    m_.reset_memory()
            else:
                T.live_episode(w, epc)
            L = lens(dec_ids, dpos)
            row["d_" + cond] = [float(L[l, a_ids[c]] - L[l, r_ids[c]]) for l in range(NL)]
            if gold_ft is not None and len(cand) >= 2:
                if epc is None:
                    for m_ in mems:
                        m_.reset_memory()
                else:
                    T.live_episode(w, epc)
                vpos = len(p) + k - 1
                Lv = lens(p + full_g[:k] + [gold_ft], vpos)
                keys = list(cand)
                rk = [sorted(keys, key=lambda k: -float(Lv[l, k])).index(gold_ft) + 1 for l in range(NL)]
                row["vrank" if cond == "told" else "vrank_" + cond] = rk
                pr = Lv[-1].exp()
                pf = mems[0].__dict__.get("_pf_now")
                row["vstat_" + cond] = {"p_gold": float(pr[gold_ft]), "p_maxval": float(max(pr[x] for x in keys)),
                                        "p_vals": float(sum(pr[x] for x in keys)), "ent": float(-(pr * Lv[-1]).sum()),
                                        "pf_vpos": float(pf[0, vpos, 0]) if pf is not None else None}
        rows.append(row)
    if (e + 1) % 5 == 0:
        print(f"[lens] {e+1}/{n_eps} rows={len(rows)} {time.time()-t0:.0f}s", flush=True)


def auc(pos, neg):
    s = sum((p_ > n_) + 0.5 * (p_ == n_) for p_ in pos for n_ in neg)
    return round(s / max(1, len(pos) * len(neg)), 3)


res = {"n": len(rows), "mem_layers": mem_layers, "per_layer": []}
vr = [r for r in rows if "vrank" in r]
res["value_chance_top1"] = round(sum(1 / r["n_vals"] for r in vr) / max(1, len(vr)), 3)
for l in range(NL):
    dt = [r["d_told"][l] for r in rows]; dw = [r["d_twin"][l] for r in rows]
    ranks = [r["vrank"][l] for r in vr]
    rt = [r["vrank_twin"][l] for r in rows if "vrank_twin" in r]; re_ = [r["vrank_empty"][l] for r in rows if "vrank_empty" in r]
    res.setdefault("ctrl", []).append({"layer": l, "twin_top1": round(sum(x == 1 for x in rt) / max(1, len(rt)), 3),
                                       "empty_top1": round(sum(x == 1 for x in re_) / max(1, len(re_)), 3)})
    res["per_layer"].append({"layer": l, "d_told": round(sum(dt) / len(dt), 2), "d_twin": round(sum(dw) / len(dw), 2),
                             "auc": auc(dt, dw), "v_top1": round(sum(x == 1 for x in ranks) / max(1, len(ranks)), 3),
                             "v_mrr": round(sum(1 / x for x in ranks) / max(1, len(ranks)), 3)})
vs = [r for r in rows if "vstat_told" in r and "vstat_twin" in r]
res["value_slot_decision"] = {"n": len(vs)}
for key in ("p_gold", "p_maxval", "p_vals", "pf_vpos"):
    a_ = [r["vstat_told"][key] for r in vs if r["vstat_told"][key] is not None]
    b_ = [r["vstat_twin"][key] for r in vs if r["vstat_twin"][key] is not None]
    res["value_slot_decision"][key] = {"told": round(sum(a_) / max(1, len(a_)), 3), "twin": round(sum(b_) / max(1, len(b_)), 3), "auc": auc(a_, b_)}
a_ = [r["vstat_told"]["ent"] for r in vs]; b_ = [r["vstat_twin"]["ent"] for r in vs]
res["value_slot_decision"]["neg_entropy"] = {"told": round(sum(a_) / max(1, len(a_)), 3), "twin": round(sum(b_) / max(1, len(b_)), 3), "auc": auc([-x for x in a_], [-x for x in b_])}
print("[lens] value_slot_decision", json.dumps(res["value_slot_decision"]), flush=True)
json.dump({"ckpt": ckpt, "res": res, "rows": rows, "sec": round(time.time() - t0)}, open(out, "w"), ensure_ascii=False, indent=1)
print("[lens] n", res["n"], "value_chance_top1", res["value_chance_top1"], "mem_layers", mem_layers, flush=True)
for d in res["per_layer"]:
    c_ = res["ctrl"][d["layer"]]
    print("[lens] L%02d d_told %6.2f d_twin %6.2f auc %.3f | value top1 told %.3f twin %.3f empty %.3f" % (d["layer"], d["d_told"], d["d_twin"], d["auc"], d["v_top1"], c_["twin_top1"], c_["empty_top1"]), flush=True)
