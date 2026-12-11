"""Relation-swap control (Fable f4): is the memory a BINDING store or a BAG of told values with the frame choosing by type?
For a told QA (q, a, v) and another told value x of the same episode, build the SWAPPED episode: every v<->x exchanged in
the told messages (same values written, same length, only the relation->value assignment changes).
Teacher-force the gold answer frame a[:a.find(v)] and read the next-token distribution over the first tokens of v and x
(final layer + per-layer lens) under: told, swapped, empty memory.
  binding  -> told prefers v, swapped prefers x
  bag      -> both prefer whichever fits the frame/prior (the same one as 'empty')
v2 (f6 E4): full value-sequence log-prob (no first-token skip), occurrence-count-checked swap, v/x order recorded,
paired margin shift + sign test + scenario-clustered bootstrap, greedy-generation arm. Bag null: swapped == told.
Run: python3 ops/evals/relswap2.py <ckpt> v9big <n_eps> out.json"""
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
    a = " ".join(m for s in ep["sessions"] for m in s["msgs"]); b = " ".join(m for s in sess for m in s["msgs"])
    if a.count(v) != b.count(x) or a.count(x) != b.count(v):
        return None                                   # overlapping strings (e.g. "8,000" in "48,000"): unsafe swap
    return dict(ep, sessions=sess)


@torch.no_grad()
def seq_lp(prefix_ids, val_ids):
    """sum log p(val_ids | prefix) at the final layer (full value sequence)."""
    for m in mems:
        m.online_update = False
    ids = prefix_ids + val_ids
    lg = torch.log_softmax(w.model(input_ids=torch.tensor([ids], device=dev)).logits[0].float(), -1)
    for m in mems:
        m.online_update = True
    n0 = len(prefix_ids)
    return float(sum(lg[n0 - 1 + j, t] for j, t in enumerate(val_ids)))


def first_after(prefix_text, val):
    pre = tok(prefix_text, add_special_tokens=False).input_ids
    full = tok(prefix_text + val, add_special_tokens=False).input_ids
    k = 0
    while k < min(len(full), len(pre)) and full[k] == pre[k]:
        k += 1
    return full, k


data = [s for s in load_multifact("dataset/multifact_test.jsonl") if len(s["facts"]) >= 3]
rng = random.Random(4243)
gate = {id(rng.choice(data)) for _ in range(30)}
plan = [(i, sc, random.Random(10000 + i)) for i, sc in enumerate(data) if id(sc) not in gate][:n_eps]
rows, t0, skip = [], time.time(), {"no_v": 0, "no_x": 0, "tok": 0, "absent": 0, "unsafe_swap": 0}
for e, (sid, sc, erng) in enumerate(plan):
    ep = _episode([sc], erng, form="direct"); ep.setdefault("final_gap", 0)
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
        sw = swapped_episode(ep, v, x)
        if sw is None:
            skip["unsafe_swap"] += 1; continue
        p = prompt_ids(q)
        fv, kv = first_after(a[:vs], v)
        fx, kx = first_after(a[:vs], x)
        k = min(kv, kx)
        while k > 0 and fv[:k] != fx[:k]:
            k -= 1
        if k >= len(fv) or k >= len(fx):
            skip["tok"] += 1; continue
        pre = p + fv[:k]
        row = {"sid": sid, "lang": "th" if any("฀" <= c <= "๿" for c in q) else "en", "q": q, "v": v, "x": x,
               "v_first": told_text.find(v) < told_text.find(x), "same_first_tok": fv[k] == fx[k]}
        for cond, epc in (("told", ep), ("swap", sw), ("empty", None)):
            if epc is None:
                for m_ in mems:
                    m_.reset_memory()
            else:
                T.live_episode(w, epc)
            row["m_" + cond] = seq_lp(pre, fv[k:]) - seq_lp(pre, fx[k:])          # >0: prefers original v
            if cond != "empty":
                g = w.generate(q, max_new_tokens=40, update_memory=False)
                row["g_" + cond] = "v" if v.lower() in g.lower() else ("x" if x.lower() in g.lower() else "-")
        rows.append(row)
    if (e + 1) % 10 == 0:
        print(f"[relswap2] {e+1}/{len(plan)} rows={len(rows)} skip={skip} {time.time()-t0:.0f}s", flush=True)

n = max(1, len(rows))
fin = lambda r, c: r["m_" + c]


def cboot(fn, B=2000):
    by = {}
    for r in rows:
        by.setdefault(r["sid"], []).append(r)
    keys, g = list(by), random.Random(0)
    vs_ = sorted(fn([r for kk in (g.choice(keys) for _ in keys) for r in by[kk]]) for _ in range(B))
    return [round(vs_[int(.025 * B)], 3), round(vs_[int(.975 * B) - 1], 3)]


shift = lambda rs: sum(r["m_told"] - r["m_swap"] for r in rs) / max(1, len(rs))
swx = lambda rs: sum(r["m_swap"] < 0 for r in rs) / max(1, len(rs))
both = lambda rs: sum(r["m_told"] > 0 and r["m_swap"] < 0 for r in rs) / max(1, len(rs))
from math import comb
npos = sum(r["m_told"] - r["m_swap"] > 0 for r in rows)
sign_p = sum(comb(n, i) for i in range(npos, n + 1)) / 2 ** n
res = {"n": len(rows), "n_scen": len({r["sid"] for r in rows}), "skip": skip,
       "margin_shift": round(shift(rows), 3), "margin_shift_ci": cboot(shift), "shift_positive": npos, "sign_p_one_sided": sign_p,
       "told_prefers_v": round(sum(r["m_told"] > 0 for r in rows) / n, 3),
       "swap_prefers_x": round(swx(rows), 3), "swap_prefers_x_ci": cboot(swx),
       "bag_null_swap_x": round(sum(r["m_told"] <= 0 for r in rows) / n, 3),
       "both_correct": round(both(rows), 3), "both_correct_ci": cboot(both),
       "empty_prefers_v": round(sum(r["m_empty"] > 0 for r in rows) / n, 3)}
for nm, sel in (("v_first", [r for r in rows if r["v_first"]]), ("x_first", [r for r in rows if not r["v_first"]]),
                ("same_first_tok", [r for r in rows if r["same_first_tok"]]), ("th", [r for r in rows if r["lang"] == "th"]),
                ("en", [r for r in rows if r["lang"] == "en"])):
    res[nm] = {"n": len(sel), "swap_prefers_x": round(swx(sel), 3) if sel else None, "shift": round(shift(sel), 2) if sel else None}
gen = {c: {k: round(sum(r["g_" + c] == k for r in rows) / n, 3) for k in ("v", "x", "-")} for c in ("told", "swap")}
res["generation"] = gen
json.dump({"ckpt": ckpt, "res": res, "rows": rows, "sec": round(time.time() - t0)}, open(out, "w"), ensure_ascii=False, indent=1)
print("[relswap2]", json.dumps(res, ensure_ascii=False), flush=True)
