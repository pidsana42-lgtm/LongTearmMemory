"""Relation-swap control (Fable f4): is the memory a BINDING store or a BAG of told values with the frame choosing by type?
For a told QA (q, a, v) and another told value x of the same episode, build the SWAPPED episode: every v<->x exchanged in
the told messages (same values written, same length, only the relation->value assignment changes).
Teacher-force the gold answer frame a[:a.find(v)] and read the next-token distribution over the first tokens of v and x
(final layer + per-layer lens) under: told, swapped, empty memory.
  binding  -> told prefers v, swapped prefers x
  bag      -> both prefer whichever fits the frame/prior (the same one as 'empty')
Run: python3 ops/evals/relswap.py <ckpt> v9big <n_eps> out.json"""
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


def prompt_ids(q):
    return tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False), add_special_tokens=False).input_ids


@torch.no_grad()
def lens(ids, pos):
    for m in mems:
        m.online_update = False
    hs = w.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True).hidden_states
    for m in mems:
        m.online_update = True
    H = torch.stack([hs[l + 1][0, pos] for l in range(NL)]).float()
    return torch.log_softmax(HEAD(NORM(H.to(hs[0].dtype))).float(), -1)


def swap_text(s, v, x):
    ph = "\u0001SWAP\u0001"
    return s.replace(v, ph).replace(x, v).replace(ph, x)


def swapped_episode(ep, v, x):
    sess = [dict(s, msgs=[swap_text(m, v, x) for m in s["msgs"]]) for s in ep["sessions"]]
    return dict(ep, sessions=sess)


def first_after(prefix_text, val):
    pre = tok(prefix_text, add_special_tokens=False).input_ids
    full = tok(prefix_text + val, add_special_tokens=False).input_ids
    k = 0
    while k < min(len(full), len(pre)) and full[k] == pre[k]:
        k += 1
    return full, k


data = [s for s in load_multifact("dataset/multifact_test.jsonl") if len(s["facts"]) >= 3]
rng = random.Random(4243)
rows, t0, skip = [], time.time(), {"no_v": 0, "no_x": 0, "tok": 0, "absent": 0}
for e in range(n_eps):
    sc = rng.choice(data)
    ep = _episode([sc], random.Random(e), form="direct"); ep.setdefault("final_gap", 0)
    vals = [f["value"] for f in sc["facts"]]
    told_text = " ".join(m for s in ep["sessions"] for m in s["msgs"])
    for qi, (q, a, v) in enumerate(ep["qa"][:3]):
        vs = a.find(v)
        if v not in vals or vs <= 0 or v not in told_text:
            skip["no_v"] += 1; continue
        others = [x for x in vals if x != v and x in told_text and v not in x and x not in v]
        if not others:
            skip["no_x"] += 1; continue
        x = random.Random(1000 * e + qi).choice(others)
        p = prompt_ids(q)
        fv, kv = first_after(a[:vs], v)
        fx, kx = first_after(a[:vs], x)
        if kv != kx or kv >= len(fv) or kx >= len(fx) or fv[:kv] != fx[:kx] or fv[kv] == fx[kx]:
            skip["tok"] += 1; continue
        tv, tx = fv[kv], fx[kx]
        ids, pos = p + fv[:kv] + [tv], len(p) + kv - 1
        row = {"lang": "th" if any("฀" <= c <= "๿" for c in q) else "en", "q": q, "v": v, "x": x}
        for cond, epc in (("told", ep), ("swap", swapped_episode(ep, v, x)), ("empty", None)):
            if epc is None:
                for m_ in mems:
                    m_.reset_memory()
            else:
                T.live_episode(w, epc)
            L = lens(ids, pos)
            row["m_" + cond] = [float(L[l, tv] - L[l, tx]) for l in range(NL)]   # >0: prefers original v
        rows.append(row)
    if (e + 1) % 10 == 0:
        print(f"[relswap] {e+1}/{n_eps} rows={len(rows)} skip={skip} {time.time()-t0:.0f}s", flush=True)

n = max(1, len(rows))
fin = lambda r, c: r["m_" + c][-1]
res = {"n": len(rows), "skip": skip,
       "told_prefers_v": round(sum(fin(r, "told") > 0 for r in rows) / n, 3),
       "swap_prefers_x": round(sum(fin(r, "swap") < 0 for r in rows) / n, 3),        # binding follows the swap
       "both_correct": round(sum(fin(r, "told") > 0 and fin(r, "swap") < 0 for r in rows) / n, 3),
       "empty_prefers_v": round(sum(fin(r, "empty") > 0 for r in rows) / n, 3),
       "mean_margin": {c: round(sum(fin(r, c) for r in rows) / n, 3) for c in ("told", "swap", "empty")}}
# split by the frame prior (empty memory): the bag hypothesis predicts swap follows the prior
for name, sel in (("prior_v", [r for r in rows if fin(r, "empty") > 0]), ("prior_x", [r for r in rows if fin(r, "empty") <= 0])):
    m = max(1, len(sel))
    res[name] = {"n": len(sel), "told_prefers_v": round(sum(fin(r, "told") > 0 for r in sel) / m, 3),
                 "swap_prefers_x": round(sum(fin(r, "swap") < 0 for r in sel) / m, 3)}
res["per_layer_both_correct"] = [round(sum(r["m_told"][l] > 0 and r["m_swap"][l] < 0 for r in rows) / n, 3) for l in range(NL)]
json.dump({"ckpt": ckpt, "res": res, "rows": rows, "sec": round(time.time() - t0)}, open(out, "w"), ensure_ascii=False, indent=1)
print("[relswap]", json.dumps({k: v_ for k, v_ in res.items() if k != "per_layer_both_correct"}, ensure_ascii=False), flush=True)
print("[relswap] per-layer both_correct", res["per_layer_both_correct"], flush=True)
