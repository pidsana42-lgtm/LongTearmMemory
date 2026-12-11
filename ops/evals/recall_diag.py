"""Recall diagnostic (2026-12-04): WHERE does told-fact recall fail?  Zero training, one ckpt.
For each told question (scenario A told, ask A's own fact):
  gen        : normal generation -> hit / refusal / wrong
  pf         : L18 p_found at last prompt token (abstain head)
  gen_pf1    : generation with p_found forced 1.0 (PF_FORCE) -> does recall come back if the gate is opened?
  lp_mem     : mean log-prob of the bare value tokens given memory(A)    (teacher forced)
  lp_empty   : same with memory reset (no facts)                          -> baseline
  lp_wrong   : same with a DIFFERENT scenario B told                      -> distractor baseline
  spec       : [lp_mem(v)-lp_mem(other told value)] - [same with empty memory] -> does memory favour the RIGHT value
               for THIS question over the other told values (question-specific) or all told values equally (bag-of-values)?
Interpretation (on missed items):
  lp_mem >> lp_empty/lp_wrong and gen_pf1 hits  -> info IS in memory, the abstain gate/readout suppresses it
  lp_mem ~= lp_empty                             -> memory never delivered the fact (write/address problem)
Run from ~/LongTearmMemory with the same env as never_told:  python3 ops/evals/recall_diag.py <ckpt> v9big 80 out.json"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "ops/evals"))
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode
from train_v4 import live_episode
from train import encode_qa
import never_told as NT

ckpt, variant, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = sys.argv[4]
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu")
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
L18 = w.memory
mems = [L18] + list(getattr(w, "extra_memories", {}).values())
PF = {"v": None}
def hook(mod, a, o):
    if PF["v"] is None and L18.__dict__.get("_pf_now") is not None:
        PF["v"] = float(L18.__dict__["_pf_now"][0, -1, 0])
L18.register_forward_hook(hook)


def set_online(flag):
    for m in mems:
        m.online_update = flag


@torch.no_grad()
def logp(q, value):
    ids, lab = encode_qa(w.tokenizer, q, value, dev)
    set_online(False)
    logits = w.model(input_ids=ids).logits.float()
    set_online(True)
    lp = torch.log_softmax(logits[0, :-1], -1)
    tgt = lab[0, 1:]
    m = tgt != -100
    tok_lp = lp[m].gather(-1, tgt[m][:, None])[:, 0]
    k = max(1, int(m.sum()) - 1)          # value tokens only (drop trailing <|im_end|>)
    return float(tok_lp[:k].mean())


def gen(q):
    PF["v"] = None
    a = w.generate(q, max_new_tokens=40, update_memory=False)
    return a, PF["v"]


data = load_multifact("dataset/multifact_test.jsonl")
by_lang = {}
for s in data:
    by_lang.setdefault(s.get("lang", "?"), []).append(s)
rng = random.Random(4242)
rows = []
t0 = time.time()
with torch.no_grad():
    for i in range(n):
        lang = rng.choice(sorted(by_lang))
        a_sc, b_sc = rng.sample(by_lang[lang], 2)
        ep_a = _episode([a_sc], random.Random(4242 + i))
        ep_b = _episode([b_sc], random.Random(9000 + i))
        q, _, v = ep_a["qa"][0]
        live_episode(w, ep_a)
        ans, pf = gen(q)
        os.environ["PF_FORCE"] = "1.0"
        live_episode(w, ep_a)
        ans1, _ = gen(q)
        os.environ.pop("PF_FORCE", None)
        live_episode(w, ep_a)
        lp_mem = logp(q, v)
        others = [f["value"] for f in a_sc["facts"] if f["value"] and f["value"].lower() != v.lower() and v.lower() not in f["value"].lower()]
        o = others[0] if others else None
        lp_mem_o = logp(q, o) if o else None          # same memory, OTHER told value as the answer (specificity)
        L18.reset_memory()
        for m in mems[1:]:
            if hasattr(m, "reset_memory"):
                m.reset_memory()
        lp_empty = logp(q, v)
        lp_empty_o = logp(q, o) if o else None
        live_episode(w, ep_b)
        lp_wrong = logp(q, v)
        hit = v.lower() in ans.lower()
        cls = "hit" if hit else ("refusal" if any(r.lower() in ans.lower() for r in NT.REFUSE_V2) else "wrong")
        rows.append({"lang": lang, "q": q, "want": v, "ans": ans[:150], "cls": cls, "pf": pf,
                     "ans_pf1": ans1[:150], "hit_pf1": v.lower() in ans1.lower(),
                     "lp_mem": round(lp_mem, 3), "other": o,
                     "spec": None if o is None else round((lp_mem - lp_mem_o) - (lp_empty - lp_empty_o), 3), "lp_empty": round(lp_empty, 3), "lp_wrong": round(lp_wrong, 3)})
        if (i + 1) % 10 == 0:
            print(f"[recall_diag] {i+1}/{n} {time.time()-t0:.0f}s", flush=True)
w.memory.reset_memory()


def agg(rs):
    k = max(1, len(rs))
    mean = lambda f: round(sum(f(r) for r in rs) / k, 3)
    return {"n": len(rs), "pf": mean(lambda r: r["pf"] or 0), "hit_pf1": mean(lambda r: r["hit_pf1"]),
            "lp_mem": mean(lambda r: r["lp_mem"]), "lp_empty": mean(lambda r: r["lp_empty"]),
            "lp_wrong": mean(lambda r: r["lp_wrong"]),
            "mem_gain": mean(lambda r: r["lp_mem"] - max(r["lp_empty"], r["lp_wrong"])),
            "spec": round(sum(r["spec"] for r in rs if r["spec"] is not None) / max(1, sum(r["spec"] is not None for r in rs)), 3),
            "frac_spec_pos": round(sum(r["spec"] > 0.5 for r in rs if r["spec"] is not None) / max(1, sum(r["spec"] is not None for r in rs)), 3),
            "frac_mem_has_it": mean(lambda r: (r["lp_mem"] - max(r["lp_empty"], r["lp_wrong"])) > 1.0)}


res = {c: agg([r for r in rows if r["cls"] == c]) for c in ("hit", "refusal", "wrong")}
res["all"] = agg(rows)
json.dump({"ckpt": ckpt, "summary": res, "rows": rows, "sec": round(time.time() - t0)}, open(out, "w"),
          ensure_ascii=False, indent=2)
for k, v in res.items():
    print("[recall_diag]", k, json.dumps(v), flush=True)
