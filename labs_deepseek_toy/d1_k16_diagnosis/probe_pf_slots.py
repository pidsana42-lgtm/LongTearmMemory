#!/usr/bin/env python3
"""D1: why does v2b collapse at K=16 while using only 1,866/8,192 slots?

Forward-only probe (NO generation) on the v2b checkpoint. For K=4/8/16 and a few
episodes we record, per asked question:
  - p_found (carbon abstain head), c5 (max slot cosine over written routed slots)
  - ||y_fast||, ||y_med|| at the last prompt token
  - which top-k slots the read actually selects, and which session(s) wrote them
and per session:
  - newly-written / overwritten slot counts, mean |dV|, consol gate
Probe metrics are joined to the gate rows' REAL hit/ref for the same episode
(same data + seeds), so we can see what separates hits from misses.

No model/training files are modified. Mac-safe: flush + os._exit(0).
Run from the repo root:
  python3 "work by deepseek 4.1 flash/d1_k16_diagnosis/probe_pf_slots.py"
"""
import json
import hashlib
import os
import sys
import time

ROOT = "/Users/phonsirithabunsri/LongTearmMemory"
CODE = f"{ROOT}/ops/colab_v2c/work"           # code path that supports v2b SVD slots (1024 x 256d at L18)
CKPT = f"{ROOT}/ops/kaggle_out_v2_slots/v2_final/v2b/unified_nested_L18_v2b_blank.pt"
DATA = "ops/localrun/dataset/multifact_test.jsonl"   # 233 lines, md5 8d28... = the gate's data_md5
GATE = f"{ROOT}/ops/kaggle_out_v2_slots/v2_final/gate_evals/gate_v2b_best.json"
OUTDIR = f"{ROOT}/work by deepseek 4.1 flash/d1_k16_diagnosis"

V2_ENV = {
    "SEM_WRITE": "pool", "SEM_RLS": "1", "SEM_LAYER": "21",
    "MEM_ABSTAIN": "carbon", "CONF_FEAT": "bounded", "CONF_BIAS": "0.5",
    "SLOT_TOPK": "2", "SLOT_TAU": "0.25", "SLOT_TEMP": "15",
    "SEM_BX": "x", "ROUTER_BAL": "1", "SLOT_CENTER": "1", "RLS_ZCA": "1",
    "SLOT_LS": "1", "SLOT_MASK_EMPTY": "1", "SLOT_CONF": "1", "STRENGTH_REFRESH": "1",
    "RESTATE": "1",
    # v2b arch
    "L18_SLOTS_PER_EXP": "1024", "SLOT_VAL_DIM": "256", "SLOT_VAL_L18_ONLY": "1",
    "MEM_EXTRA_LAYERS": "12",
    # probe only
    "SLOT_PROBE": "1", "FEAT_PROBE": "1", "LAYER_PROBE": "1",
}
os.environ.update(V2_ENV)

KS = [int(x) for x in os.environ.get("PROBE_KS", "4,8,16").split(",")]
N_EPS = int(os.environ.get("PROBE_N_EPS", "2"))

os.chdir(ROOT)
sys.path.insert(0, f"{CODE}/ops/evals")
sys.path.insert(0, CODE)

import torch  # noqa: E402
import train_nested  # noqa: E402
import train_v4 as T  # noqa: E402
from config import ProjectConfig  # noqa: E402
from length_sweep_common import build  # noqa: E402
from Model.qwen_memory import QwenMemoryWrapper  # noqa: E402
from eval_nested import _feed  # noqa: E402
from sys_prompt import with_sys  # noqa: E402

T0 = time.time()


def log(*a):
    print("[probe]", *a, flush=True)


def md5_file(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


log("data", DATA, "lines", sum(1 for _ in open(DATA)), "md5", md5_file(DATA))
dev = "mps" if torch.backends.mps.is_available() else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options("v2b"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
T.load_resized(w, CKPT)
w.model.eval()
mem = w.memory
tok = w.tokenizer
assert tuple(mem.slot_values.shape) == (8, 1024, 256), tuple(mem.slot_values.shape)
log(f"loaded {CKPT} dev={dev} L18 slot_values={tuple(mem.slot_values.shape)} peers={sorted(w.extra_memories)}")

E_N, SN = mem.n_experts, mem.slot_values.shape[1]
KEXP = min(mem.k_experts, E_N)
TK = min(int(os.environ.get("SLOT_TOPK", "2")), SN)
TAU = float(os.environ.get("SLOT_TAU", "0.25"))
log(f"E={E_N} Sn={SN} k_experts={KEXP} slot_topk={TK} tau={TAU}")

# gate rows -> real hit/ref for told questions (same episode seeds e=0..)
gate = json.load(open(GATE))
gate_lookup = {}
for r in gate["ls_rows"]:
    if r["kind"] == "told":
        gate_lookup[(r["K"], r["e"], r["pos"], str(r["v"]).strip().lower())] = r
log("gate rows indexed", len(gate_lookup))

# capture the input hidden state of the L18 memory layer
CAP = {}


def pre_hook(_m, inp):
    CAP["h"] = inp[0]


mem.register_forward_pre_hook(pre_hook)


def clear_probes():
    for m in w.mems:
        for k in ("_ynorm", "_feats", "_lp", "_pf_now"):
            m.__dict__.pop(k, None)


def read_slots_last(x):
    """Top-k slot addresses the forward read selects at the last token (routed experts)."""
    xn = mem._slot_qn(x)[0, -1]                      # (D,)
    keys = mem._slot_kn()                            # (E, Sn, D)
    r = mem._route_logits(x)[0, -1]
    if hasattr(mem, "router_bias"):
        top_exp = (r.detach() + mem.router_bias).topk(KEXP).indices
    else:
        top_exp = r.topk(KEXP).indices
    reads = []
    for e in top_exp.tolist():
        Ve = mem.slot_values[e]
        has_v = Ve.norm(dim=-1) > 1e-6
        scores = xn @ keys[e].T
        scores = scores.masked_fill(~has_v, -1.0)
        ts = scores.topk(TK)
        for s, c in zip(ts.indices.tolist(), ts.values.tolist()):
            reads.append({"e": int(e), "s": int(s), "flat": int(e * SN + s), "cos": float(c)})
    return reads


@torch.no_grad()
def ask_metrics(q):
    msgs = with_sys([{"role": "user", "content": q}], q)
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    clear_probes()
    # mimic generate(update_memory=False): primary layer does not write, peers keep their default
    mem.online_update = False
    try:
        byp = w.bypass_memory
        w.bypass_memory = False
        _ = w.model(input_ids=ids)
        w.bypass_memory = byp
    finally:
        mem.online_update = True
    h = CAP.get("h")
    x = mem.in_norm(h.float())
    pf = float(mem.__dict__["_pf_now"][0, -1, 0]) if "_pf_now" in mem.__dict__ else None
    c5 = None
    feats = None
    if "_feats" in mem.__dict__ and mem._feats is not None:
        fv = mem._feats[0, -1]
        feats = [float(z) for z in fv.tolist()]
        c5 = feats[4]
    yn = mem.__dict__.get("_ynorm")
    yf = ym = None
    if yn:
        yf, ym = yn[-1]
    g_read = None
    lp = mem.__dict__.get("_lp")
    if lp is not None:
        g_read = lp.get("g_read")
    reads = read_slots_last(x)
    return {"p_found": pf, "c5": c5, "feats": feats, "g_read": g_read,
            "yfast": yf, "ymed": ym, "reads": reads, "q_tokens": int(ids.shape[1])}


def session_write(before):
    after = mem.slot_values.detach()
    d = (after - before).norm(dim=-1).reshape(-1)
    idx = (d > 1e-6).nonzero().squeeze(-1).tolist()
    return idx, float(d[d > 1e-6].mean()) if idx else 0.0


episodes = build(KS, n_eps=N_EPS, path=DATA)
log("episodes", len(episodes), "ks", KS, "n_eps", N_EPS)

rows, write_rows = [], []
with torch.no_grad():
    for E in episodes:
        K, e, lang = E["K"], E["e"], E["lang"]
        mem.reset_memory()
        W = {}               # session idx -> set(flat written slots)
        write_stats = []
        for si, s in enumerate(E["ep"]["sessions"]):
            if si > 0 and s["gap"]:
                mem.forget(days=float(s["gap"]))
            for msg in s["msgs"]:
                _feed(w, msg)
            before = mem.slot_values.detach().clone()
            st = w.end_session() or {}
            idx, mdv = session_write(before)
            prior = set().union(*W.values()) if W else set()   # BEFORE adding this session
            W[si] = set(idx)
            write_stats.append({
                "session": si, "touched": len(W[si]),
                "new_vs_prior": len(W[si] - prior),
                "retouch_prev": len(W[si] & prior),
                "cum_unique": len(set().union(*W.values())),
                "mean_abs_dV": round(mdv, 5),
                "consol_gate": round(float(st.get("consol_gate_mean", float("nan"))), 5),
                "ls_active": int(st.get("ls_active", -1)),
            })
        all_written = set().union(*W.values()) if W else set()
        multi = sum(1 for f in all_written if sum(f in W[j] for j in W) >= 2)
        write_rows.append({"K": K, "e": e, "lang": lang, "n_facts": E["n_facts"],
                           "sessions": len(W), "unique_slots": len(all_written),
                           "multi_session_slots": multi,
                           "per_session": write_stats})

        def own(flat, pos):
            owners = [j for j in W if flat in W[j]]
            if pos in owners:
                return "correct", len(owners)
            if owners:
                return "other", len(owners)
            return "empty", 0

        for q, a, v, pos in E["told"]:
            m = ask_metrics(q)
            g = gate_lookup.get((K, e, pos, str(v).strip().lower()))
            cats = [own(f["flat"], pos)[0] for f in m["reads"]]
            nowners = [own(f["flat"], pos)[1] for f in m["reads"]]
            rows.append({"K": K, "e": e, "pos": pos, "kind": "told", "lang": lang,
                         "v": v, "n_facts": E["n_facts"],
                         "p_found": m["p_found"], "c5": m["c5"], "feats": m["feats"],
                         "g_read": m["g_read"],
                         "yfast": m["yfast"], "ymed": m["ymed"],
                         "read_correct": cats.count("correct"),
                         "read_other": cats.count("other"),
                         "read_empty": cats.count("empty"),
                         "read_n": len(cats),
                         "mean_owners": (sum(nowners) / len(nowners)) if nowners else 0.0,
                         "gate_hit": bool(g["hit"]) if g else None,
                         "gate_ref": bool(g["ref"]) if g else None,
                         "gate_ans": g["ans"] if g else None})
        def owners_of(flat):
            return sum(flat in W[j] for j in W)

        for q, v in E["never"]:
            m = ask_metrics(q)
            own_n = [owners_of(f["flat"]) for f in m["reads"]]
            rows.append({"K": K, "e": e, "kind": "never", "lang": lang,
                         "p_found": m["p_found"], "c5": m["c5"], "feats": m["feats"],
                         "g_read": m["g_read"],
                         "yfast": m["yfast"], "ymed": m["ymed"],
                         "read_n": len(m["reads"]),
                         "read_correct": None, "read_other": None, "read_empty": None,
                         "mean_owners": (sum(own_n) / len(own_n)) if own_n else 0.0,
                         "read_written_frac": (sum(1 for o in own_n if o > 0) / len(own_n)) if own_n else 0.0})
        log(f"K={K} e={e} facts={E['n_facts']} told={len(E['told'])} never={len(E['never'])} "
            f"unique_slots={len(all_written)} {time.time()-T0:.0f}s")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


summary = {}
for K in KS:
    t = [r for r in rows if r["K"] == K and r["kind"] == "told"]
    n = [r for r in rows if r["K"] == K and r["kind"] == "never"]
    wr = [r for r in write_rows if r["K"] == K]
    th = [r for r in t if r["gate_hit"] is True]
    tm = [r for r in t if r["gate_hit"] is False]
    rn = sum(r["read_n"] for r in t) or 1
    summary[str(K)] = {
        "n_told": len(t), "n_never": len(n), "n_eps": len(wr),
        "p_found_told": mean([r["p_found"] for r in t]),
        "p_found_never": mean([r["p_found"] for r in n]),
        "g_read_told": mean([r["g_read"] for r in t]),
        "g_read_never": mean([r["g_read"] for r in n]),
        "feats_told": [mean([(r["feats"] or [None] * 6)[i] for r in t]) for i in range(6)],
        "feats_never": [mean([(r["feats"] or [None] * 6)[i] for r in n]) for i in range(6)],
        "c5_told": mean([r["c5"] for r in t]),
        "c5_never": mean([r["c5"] for r in n]),
        "c5_frac_above_tau_told": mean([1.0 if (r["c5"] or 0) > TAU else 0.0 for r in t]),
        "c5_frac_above_tau_never": mean([1.0 if (r["c5"] or 0) > TAU else 0.0 for r in n]),
        "yfast_told": mean([r["yfast"] for r in t]),
        "ymed_told": mean([r["ymed"] for r in t]),
        "ymed_over_yfast_told": mean([(r["ymed"] / r["yfast"]) if r["yfast"] else None for r in t]),
        "yfast_never": mean([r["yfast"] for r in n]),
        "ymed_never": mean([r["ymed"] for r in n]),
        "read_correct_frac": round(sum(r["read_correct"] for r in t) / rn, 4),
        "read_other_frac": round(sum(r["read_other"] for r in t) / rn, 4),
        "read_empty_frac": round(sum(r["read_empty"] for r in t) / rn, 4),
        "mean_session_owners_per_read": mean([r["mean_owners"] for r in t]),
        "never_mean_session_owners_per_read": mean([r["mean_owners"] for r in n]),
        "never_read_written_frac": mean([r["read_written_frac"] for r in n]),
        "gate_hits_in_probe": len(th), "gate_misses_in_probe": len(tm),
        "hit_p_found": mean([r["p_found"] for r in th]),
        "miss_p_found": mean([r["p_found"] for r in tm]),
        "hit_c5": mean([r["c5"] for r in th]),
        "miss_c5": mean([r["c5"] for r in tm]),
        "hit_ymed": mean([r["ymed"] for r in th]),
        "miss_ymed": mean([r["ymed"] for r in tm]),
        "hit_ymed_over_yfast": mean([(r["ymed"] / r["yfast"]) if r["yfast"] else None for r in th]),
        "miss_ymed_over_yfast": mean([(r["ymed"] / r["yfast"]) if r["yfast"] else None for r in tm]),
        "writes": {
            "mean_unique_slots": mean([r["unique_slots"] for r in wr]),
            "mean_multi_session_slots": mean([r["multi_session_slots"] for r in wr]),
            "mean_touched_per_session": round(sum(sum(s["touched"] for s in r["per_session"]) for r in wr) /
                                              max(1, sum(len(r["per_session"]) for r in wr)), 2),
            "mean_new_vs_prior_per_session": round(sum(sum(s["new_vs_prior"] for s in r["per_session"]) for r in wr) /
                                                   max(1, sum(len(r["per_session"]) for r in wr)), 2),
            "mean_retouch_prev_per_session": round(sum(sum(s["retouch_prev"] for s in r["per_session"]) for r in wr) /
                                                   max(1, sum(len(r["per_session"]) for r in wr)), 2),
            "mean_abs_dV": round(sum(sum(s["mean_abs_dV"] for s in r["per_session"]) for r in wr) /
                                 max(1, sum(len(r["per_session"]) for r in wr)), 5),
            "mean_consol_gate": round(sum(sum(s["consol_gate"] for s in r["per_session"]) for r in wr) /
                                      max(1, sum(len(r["per_session"]) for r in wr)), 5),
            "total_slots": E_N * SN,
        },
    }

res = {"ckpt": CKPT, "arm": "v2b", "dev": dev, "data": DATA, "data_md5": md5_file(DATA),
       "ks": KS, "n_eps": N_EPS, "tau": TAU, "env": V2_ENV,
       "summary": summary, "write_rows": write_rows, "rows": rows,
       "sec": round(time.time() - T0, 1)}
os.makedirs(OUTDIR, exist_ok=True)
out = f"{OUTDIR}/probe_pf_slots.json"
with open(out, "w") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1)
    fh.flush()
    os.fsync(fh.fileno())
log("wrote", out)
print("PROBE_SUMMARY:", json.dumps(summary), flush=True)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
