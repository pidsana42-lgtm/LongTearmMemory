"""f2 binding probe (Fable round 2), zero training. WHERE does question->value binding fail?
Per episode (one multifact scenario, >=3 facts) and per memory layer with a ridge (RLS) fast memory:
  (a) ridge attribution: c_j = w_j_eff * k_j . (G+lam I)^-1 q   (read is linear in the writes), q = question query at the
      decision token (last prompt token). Fact score = sum of c_j over writes whose VALUE token is in/near that fact's value
      span. Also raw cosine (max k_j . q over the fact's writes).  -> gold rank among the episode's facts (top1, MRR)
  (b) statement-as-query: q taken at the token just before the value inside the told message (same layer, query map)
      -> if (b) ranks gold well but (a) does not: question and statement keys live in different spaces (mechanism #1)
  (c) behaviour rank: summed log-prob of each told value as the answer, memory minus empty memory, normal vs SLOT_OFF=1
      -> gold rank among told values; slot path vs fast path contribution
Run (same env as never_told): python3 ops/evals/binding_probe.py <ckpt> v9big <n_eps> out.json"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd())
os.environ["FAST_PROBE"] = "1"
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode
from train import encode_qa

ckpt, variant, n_eps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu")
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
tok = w.tokenizer
mems = [w.memory] + [m for _, m in sorted(getattr(w, "extra_memories", {}).items())]
names = ["L18"] + [f"L{li}" for li, _ in sorted(getattr(w, "extra_memories", {}).items())]
rls_mems = [(n, m) for n, m in zip(names, mems) if getattr(m, "rls", False)]
print("layers", names, "rls:", [n for n, _ in rls_mems], flush=True)

# capture per-forward input ids and each memory's input hidden state
FWD = {"ids": [], "h": {n: [] for n, _ in rls_mems}}
w.model.register_forward_pre_hook(lambda mod, a, kw: FWD["ids"].append((kw.get("input_ids") if kw.get("input_ids") is not None else a[0])[0].tolist()), with_kwargs=True)
for n, m in rls_mems:
    m.register_forward_pre_hook(lambda mod, a, n=n: FWD["h"][n].append(a[0].detach()[0]))


def char_spans(ids):
    """token index -> (char_start, char_end) in the decoded string"""
    spans, text = [], ""
    for i in range(len(ids)):
        s = tok.decode(ids[: i + 1])
        spans.append((len(text), len(s))); text = s
    return text, spans


def value_tokens(ids, value):
    text, spans = char_spans(ids)
    p = text.lower().find(value.lower())
    if p < 0:
        return None
    e = p + len(value)
    toks = [i for i, (a, b) in enumerate(spans) if b > p and a < e]
    return (toks[0], toks[-1]) if toks else None


@torch.no_grad()
def lp_value(q, v):
    ids, lbl = encode_qa(tok, q, v, dev)
    for m in mems:
        m.online_update = False
    lg = w.model(input_ids=ids).logits[0, :-1].float()
    for m in mems:
        m.online_update = True
    tgt = lbl[0, 1:]; msk = tgt != -100
    return float(torch.log_softmax(lg[msk], -1).gather(-1, tgt[msk][:, None]).sum())


def rank_of(scores, gold):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return order.index(gold) + 1


data = [s for s in load_multifact("dataset/multifact_test.jsonl") if len(s["facts"]) >= 3]
rng = random.Random(777)
R = {n: {"ridge": [], "cos": [], "stmt": []} for n, _ in rls_mems}
NF = []
B = {"normal": [], "slot_off": []}
t0 = time.time()
for e in range(n_eps):
    sc = rng.choice(data)
    ep = _episode([sc], random.Random(e), form="direct")
    vals = [f["value"] for f in sc["facts"]]
    FWD["ids"].clear()
    for n, m in rls_mems:
        FWD["h"][n].clear(); m.__dict__["_probe_kv"] = []
    with torch.no_grad():
        T.live_episode(w, ep)
    msg_ids = [ids for ids in FWD["ids"] if len(ids) > 1]
    for n, m in rls_mems:
        P = m._probe_kv
        hs = [h for h in FWD["h"][n] if h.shape[0] > 1]
        if len(P) != len(msg_ids) or len(hs) != len(msg_ids):
            print("skip align", n, len(P), len(msg_ids), len(hs), flush=True); continue
        # effective weight of each write = w * product of later calls' keep (decay of older writes)
        keeps = [p[3] for p in P]
        later = [float(torch.tensor(keeps[c + 1:]).prod()) if c + 1 < len(keeps) else 1.0 for c in range(len(P))]
        G = m.G_rls.float()
        A = G + m.rls_lam * torch.eye(G.shape[0], device=G.device)
        # fact -> (call index, write indices)
        fw = {}
        for fi, v in enumerate(vals):
            for c, ids in enumerate(msg_ids):
                sp = value_tokens(ids, v)
                if sp:
                    s0, s1 = sp
                    js = [j for j in range(P[c][0].shape[0]) if s0 - 2 <= j + 1 <= s1]   # write j pairs key t=j with value token j+1
                    if js:
                        fw[fi] = (c, js, s0); break
        for qi, (q_text, _, gv) in enumerate(ep["qa"]):
            gold = next((i for i, v in enumerate(vals) if v == gv), None)
            if gold is None or gold not in fw or len(fw) < 3:
                continue
            FWD["ids"].clear(); FWD["h"][n].clear()
            p_ids = tok(tok.apply_chat_template([{"role": "user", "content": q_text}], tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False), add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
            for mm in mems:
                mm.online_update = False
            with torch.no_grad():
                w.model(input_ids=p_ids)
            for mm in mems:
                mm.online_update = True
            hq = FWD["h"][n][-1]
            with torch.no_grad():
                xq = m.in_norm(hq.float())
                q = m._feat(xq[None], query=True)[0, -1]
                Z = torch.linalg.solve(A, q)
                ridge, cos, stmt = [], [], []
                keys = list(fw)
                for fi in keys:
                    c, js, s0 = fw[fi]
                    k, _, wt, _ = P[c]
                    kj, wj = k[js].float(), wt[js].float() * later[c]
                    ridge.append(float((wj * (kj @ Z)).sum()))
                    cos.append(float((kj @ q).max()))
                # (b) rank: score every fact's writes against the GOLD statement query
                cg, jsg, s0g = fw[gold]
                xs = m.in_norm(hs[cg][max(0, s0g - 1)].float())
                qs = m._feat(xs[None, None], query=True)[0, 0]
                Zs = torch.linalg.solve(A, qs)
                stmt = []
                for fi in keys:
                    c, js, _ = fw[fi]
                    k, _, wt, _ = P[c]
                    stmt.append(float(((wt[js].float() * later[c]) * (k[js].float() @ Zs)).sum()))
            gpos = keys.index(gold); NF.append(len(keys))
            R[n]["ridge"].append(rank_of(ridge, gpos)); R[n]["cos"].append(rank_of(cos, gpos)); R[n]["stmt"].append(rank_of(stmt, gpos))
    # (c) behaviour rank (memory minus empty) normal vs SLOT_OFF
    for mode in ("normal", "slot_off"):
        if mode == "slot_off":
            os.environ["SLOT_OFF"] = "1"
        T.live_episode(w, ep)
        for q_text, _, gv in ep["qa"][:3]:
            T.live_episode(w, ep)
            lm = [lp_value(q_text, v) for v in vals]
            for mm in mems:
                mm.reset_memory()
            le = [lp_value(q_text, v) for v in vals]
            gold = vals.index(gv) if gv in vals else None
            if gold is not None:
                B[mode].append(rank_of([a - b for a, b in zip(lm, le)], gold))
        os.environ.pop("SLOT_OFF", None)
    if (e + 1) % 5 == 0:
        print(f"[binding] {e+1}/{n_eps} {time.time()-t0:.0f}s", flush=True)


def summ(rs):
    n = len(rs)
    return {"n": n, "top1": round(sum(r == 1 for r in rs) / max(1, n), 3), "mrr": round(sum(1 / r for r in rs) / max(1, n), 3)}


res = {n: {k: summ(v) for k, v in d.items()} for n, d in R.items()}
res["behaviour"] = {k: summ(v) for k, v in B.items()}
res["chance_top1"] = round(sum(1 / x for x in NF) / max(1, len(NF)), 3)
res["mean_facts"] = round(sum(NF) / max(1, len(NF)), 2)
json.dump({"ckpt": ckpt, "res": res, "sec": round(time.time() - t0)}, open(out, "w"), indent=2)
for k, v in res.items():
    print("[binding]", k, json.dumps(v), flush=True)
