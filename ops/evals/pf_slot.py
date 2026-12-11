"""f4 check (Fable): is the L18 abstain head structurally blind at the value slot because its match features are cummax'ed
over the whole prompt? Teacher-force prompt + answer frame up to the value; read L18 p_found at the value slot for told vs
value-removed twin memory; AUC with cummax (as trained) and with CONF_NO_CUMMAX=1 (per-token features, diagnostic only).
Run: python3 ops/evals/pf_slot.py <ckpt> v9big <n_eps> out.json"""
import json, os, random, sys, time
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
def pf_at(ids, pos):
    for m in mems:
        m.online_update = False
    w.model(input_ids=torch.tensor([ids], device=dev))
    for m in mems:
        m.online_update = True
    pf = w.memory.__dict__.get("_pf_now")
    return float(pf[0, pos, 0]), float(pf[0, len(ids) - len(ids), 0])


def auc(pos, neg):
    s = sum((p > n_) + 0.5 * (p == n_) for p in pos for n_ in neg)
    return round(s / max(1, len(pos) * len(neg)), 3)


data = [s for s in load_multifact("dataset/multifact_test.jsonl") if len(s["facts"]) >= 3]
rng = random.Random(4243)
R = {"cummax": {"told": [], "twin": []}, "nocummax": {"told": [], "twin": []}}
t0 = time.time()
for e in range(n_eps):
    sc = rng.choice(data)
    ep = _episode([sc], random.Random(e), form="direct"); ep.setdefault("final_gap", 0)
    for q, a, v in ep["qa"][:3]:
        i = a.find(v)
        if i <= 0:
            continue
        vl = v.lower()
        sess = [dict(s_, msgs=[m for m in s_["msgs"] if vl not in m.lower()]) for s_ in ep["sessions"]]
        if sum(len(s_["msgs"]) for s_ in sess) == 0:
            continue
        tw = dict(ep, sessions=sess)
        ids = prompt_ids(q) + tok(a[:i].rstrip(), add_special_tokens=False).input_ids
        vpos = len(ids) - 1                       # output here predicts the first value token
        for cond, epc in (("told", ep), ("twin", tw)):
            for mode in ("cummax", "nocummax"):           # memory written identically; only the probe read differs
                T.live_episode(w, epc)
                if mode == "nocummax":
                    os.environ["CONF_NO_CUMMAX"] = "1"
                R[mode][cond].append(pf_at(ids, vpos)[0])
                os.environ.pop("CONF_NO_CUMMAX", None)
    if (e + 1) % 10 == 0:
        print(f"[pf_slot] {e+1}/{n_eps} pairs={len(R['cummax']['told'])} {time.time()-t0:.0f}s", flush=True)
res = {m: {"n": len(d["told"]), "pf_told": round(sum(d["told"]) / max(1, len(d["told"])), 3),
           "pf_twin": round(sum(d["twin"]) / max(1, len(d["twin"])), 3), "auc": auc(d["told"], d["twin"])} for m, d in R.items()}
json.dump({"ckpt": ckpt, "res": res, "raw": R}, open(out, "w"), indent=1)
print("[pf_slot]", json.dumps(res), flush=True)
