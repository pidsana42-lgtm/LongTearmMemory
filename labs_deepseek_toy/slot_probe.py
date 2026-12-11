#!/usr/bin/env python3
"""D0-b: where does the capacity go?  Write overwrite  vs  read retrieval miss  vs  y_fast interference.

D0-a (strength_probe.py) showed expert_strength decay is NOT the cause: forcing strength back to 1.0 changes
recall by +0.00 at every K.  This probe separates the remaining three suspects on the same checkpoint.

Stage `stats` (no generation), K = 1,4,8,16,32, paper episodes (233-line snapshot):
  1. Wrap every layer's `_consolidate_own` (L12, L18 = primary, L22).  For each session record
       - unique slots touched out of E*Sn = 8*256 = 2048 (per layer, per expert 0..7),
       - how many touched slots were already written by an earlier session (overwrite),
       - the consolidated-cue count / mean gate / expert_strength of that session;
     and for the slots written in session 0, the cosine between V right after session 0 and V after the last
     session  -> "overwrite rate of the oldest facts".
  2. Collect the keys actually written by flush_sem of L18 over the episode (FAST_PROBE hook inside flush_sem;
     only the primary layer has SEM_WRITE) and report effective rank of [keys] (weighted by the write strength
     w_t = theta/max_lr): rank covering 90% / 99% of energy, participation ratio, entropy rank, and the energy
     fraction inside the top-17 directions (the r=17 assumed by the toy), plus the same cumulative per session.

Stage `ablate`, K = 8 only, the same 6 episodes where base recall = .111:
  base        : unchanged (sanity: must reproduce ~.111)
  m_zero      : after live_episode, M.zero_() on all layers (keep G_rls and V) -> is the last session's y_fast
                swamping y_med inside out_norm(y_fast + y_med)?
  no_overwrite: first-write-wins across sessions (a slot already written by an earlier session is restored to its
                old value after consolidation, same router + topk2 read) -> how much recall comes back if later
                sessions cannot overwrite older slots?
  oracle_read : for a question about a fact from session s, the read may only use the slots written in session s
                (V snapshot taken right after session s, every other slot zeroed; router and topk2 unchanged)
                -> is the loss a retrieval miss (wrong slot / wrong session)?

Environment: the v30g flags are set as defaults before any project import; the loaded memory modules are asserted
(load_state_dict(strict=False) drops missing modules silently).  Data is LOCKED to the 233-line snapshot the paper
used, with an assert + md5 printed into the output.

Run (sequential, one stage per process):
  python3 "work by deepseek 4.1 flash/slot_probe.py" <ckpt> v9big <outdir> stats
  python3 "work by deepseek 4.1 flash/slot_probe.py" <ckpt> v9big <outdir> ablate
Stage results are appended to <outdir>/slot_<stage>.jsonl after every episode (fsync) and summarised into
<outdir>/slot_<stage>.json; the process then hard-exits (SLOT_HARD_EXIT=0 to disable), because this Mac aborts with
exit 134/139 during interpreter teardown (numpy 2 vs numexpr/bottleneck) AFTER all work is written.
"""
import hashlib
import json
import os
import sys
import time

# --- 1) checkpoint env, set before ANY project import (Model/train_v4 read os.environ at module/construct time) ---
V30G_ENV = {
    "SEM_WRITE": "pool", "SEM_RLS": "1", "SEM_LAYER": "21",
    "MEM_ABSTAIN": "carbon", "CONF_FEAT": "bounded", "CONF_BIAS": "0.5",
    "SLOT_TOPK": "2", "SLOT_TAU": "0.25", "SLOT_TEMP": "15",
    "MEM_CKPT": "16", "LORA_START": "6", "RESTATE": "1",
}
for _k, _v in V30G_ENV.items():
    os.environ.setdefault(_k, _v)
os.environ.setdefault("FAST_PROBE", "1")      # flush_sem stores (k, v, w_t, keep) of every write; L18 only

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ops", "evals"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import train_nested  # noqa: E402
import train_v4 as T  # noqa: E402
from config import ProjectConfig, get_default_device  # noqa: E402
from length_sweep_common import build  # noqa: E402
from Model.nested_memory import NestedMemoryLayer  # noqa: E402
from Model.qwen_memory import QwenMemoryWrapper  # noqa: E402
from never_told import REFUSE_V2  # noqa: E402

if len(sys.argv) < 5 or sys.argv[4] not in ("stats", "ablate"):
    sys.exit("usage: slot_probe.py <ckpt> <variant> <outdir> stats|ablate")
ckpt, variant, outdir, STAGE = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

KS_STATS = [int(x) for x in os.environ.get("SLOT_KS", "1,4,8,16,32").split(",")]
K_ABL = int(os.environ.get("SLOT_K_ABL", "8"))
MAX_NEW = int(os.environ.get("PROBE_MAXNEW", "40"))   # 40 == length_sweep_mem.py
DATA = os.environ.get("PROBE_DATA", "ops/localrun/dataset/multifact_test.jsonl")
N_LINES = sum(1 for _ in open(DATA))
assert N_LINES == 233, f"{DATA} has {N_LINES} lines, expected the paper's 233-line snapshot"
MD5 = hashlib.md5(open(DATA, "rb").read()).hexdigest()
os.makedirs(outdir, exist_ok=True)

dev = os.environ.get("PROBE_DEV") or get_default_device()
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
T.load_resized(w, ckpt)
w.model.eval()
mem = w.memory

print(f"[probe] env: " + " ".join(f"{k}={v}" for k, v in V30G_ENV.items()), flush=True)
print(f"[probe] data={DATA} lines={N_LINES} md5={MD5}", flush=True)
print(f"[probe] loaded: sem={mem.sem!r} rls={getattr(mem, 'rls', None)} abstain={mem.abstain!r} "
      f"extra_layers={sorted(getattr(w, 'extra_memories', {}))} slot_values={tuple(mem.slot_values.shape)}", flush=True)
assert getattr(mem, "rls", False), "SEM_RLS=1 did not take effect -> the RLS store was dropped by strict=False"
assert mem.sem == "pool", f"SEM_WRITE=pool did not take effect (sem={mem.sem!r})"
assert mem.abstain == "carbon", f"MEM_ABSTAIN=carbon did not take effect (abstain={mem.abstain!r})"
assert getattr(mem, "conf_feat", "") == "bounded", "CONF_FEAT=bounded did not take effect"
assert hasattr(mem, "G_rls") and hasattr(mem, "G_fam"), "RLS/familiarity buffers absent after load"
assert set(w.extra_memories) == {12, 22}, f"expected memory layers at 12 and 22, got {sorted(w.extra_memories)}"
assert tuple(mem.slot_values.shape) == (8, 256, 1024), f"unexpected slot_values shape {tuple(mem.slot_values.shape)}"

LAYERS = {"L18": w.memory, "L12": w.extra_memories[12], "L22": w.extra_memories[22]}
for _name, _layer in LAYERS.items():
    if _name != "L18":
        assert not getattr(_layer, "sem", ""), f"{_name} unexpectedly has SEM_WRITE -> key capture would be ambiguous"
    _layer.__dict__["_d0_name"] = _name

ORIG_CONSOL = NestedMemoryLayer._consolidate_own      # unbound; every layer is this class
E_NUM, SN = 8, 256
N_SLOTS = E_NUM * SN

# ------------------------------------------------------------------ recording / patches
REC = {}
MODE = {"no_overwrite": False, "snap": False}


def reset_rec(snap=False):
    REC.clear()
    REC.update({"sess": -1, "per_sess": {}, "prev": {}, "s0": {}, "snap": {}, "keys_by_sess": {},
                "final_V": {}})
    MODE["snap"] = snap
    MODE["no_overwrite"] = False


def make_consol(name):
    def wrapped():
        layer = LAYERS[name]
        V0 = layer.slot_values.detach().clone()
        out = ORIG_CONSOL(layer)
        V1 = layer.slot_values.detach().clone()
        prev = REC["prev"].setdefault(name, set())
        if MODE["no_overwrite"] and prev:
            flat1, flat0 = V1.reshape(-1, V1.shape[-1]), V0.reshape(-1, V0.shape[-1])
            idx = torch.tensor(sorted(prev), device=V1.device, dtype=torch.long)
            flat1[idx] = flat0[idx]
            layer.slot_values.copy_(flat1.reshape_as(V1))
            V1 = layer.slot_values.detach().clone()
        d = (V1 - V0).abs().amax(-1).flatten()
        touched = torch.nonzero(d > 1e-6).flatten().tolist()
        tset = set(touched)
        S = REC["sess"]
        per_exp = [0] * E_NUM
        for i in touched:
            per_exp[i // SN] += 1
        REC["per_sess"].setdefault(S, {})[name] = {
            "sess": S, "n_touched": len(tset), "per_expert": per_exp,
            "n_overwrite_prev": len(tset & prev), "n_new": len(tset - prev),
            "touched": touched,
            "consolidated": out.get("consolidated"), "consol_gate_mean": out.get("consol_gate_mean"),
            "strength": round(float(layer.expert_strength.mean()), 4),
            "mean_absdelta": round(float(d[touched].mean()), 6) if touched else 0.0,
        }
        if S == 0:
            REC["s0"][name] = {"slots": sorted(tset), "V": V1.clone()}
        prev |= tset
        REC["prev"][name] = prev
        if MODE["snap"]:
            REC["snap"].setdefault(S, {})[name] = {"V": V1.clone(), "slots": sorted(tset)}
        REC["final_V"][name] = V1
        return out
    return wrapped


for _name, _layer in LAYERS.items():
    _layer.__dict__["_consolidate_own"] = make_consol(_name)     # instance attr shadows the class method

_orig_end = w.end_session
_orig_reset = mem.reset_memory


def end_session():
    REC["sess"] += 1
    # keys actually written this session (flush_sem records (k, v, w_t, keep)); keep only k and w on CPU
    REC["keys_by_sess"][REC["sess"]] = [(k.float().cpu(), w.float().cpu())
                                         for (k, _v, w, _keep) in mem.__dict__.pop("_probe_kv", [])]
    return _orig_end()


def reset_memory():
    REC["sess"] = -1
    REC["keys_by_sess"] = {}
    mem.__dict__.pop("_probe_kv", None)
    return _orig_reset()


w.end_session = end_session
mem.reset_memory = reset_memory


# ------------------------------------------------------------------ helpers
def _gram_add(G, wsum, n, kv, weight):
    """Accumulate the (weighted) key Gram G += sum_t w_t k_t k_t^T  (keys are unit-normalised by _feat)."""
    for k, w in kv:
        kd, wd = k.double(), w.double().clamp(min=0.0)
        if weight:
            G += kd.T @ (kd * wd[:, None])
            wsum += float(wd.sum())
        else:
            G += kd.T @ kd
            wsum += float(kd.shape[0])
        n += int(kd.shape[0])
    return G, wsum, n


def rank_stats(G, wsum, n, d, key_space):
    """Effective rank from the key Gram (eigenvalues = squared singular values / normaliser)."""
    if n == 0 or wsum <= 0:
        return {"n": int(n)}
    ev = torch.linalg.eigvalsh(G / wsum).flip(0).clamp(min=0.0)
    tot = ev.sum()
    if float(tot) <= 0.0:
        return {"n": int(n)}
    e = ev / tot
    cum = torch.cumsum(e, 0)

    def rank(th):
        return int((cum < th).sum().item()) + 1

    ent = -(e[e > 0] * e[e > 0].log()).sum()
    return {"n": int(n), "d": int(d), "key_space": key_space,
            "rank90": rank(0.90), "rank99": rank(0.99),
            "pr": round(float(tot ** 2 / (ev ** 2).sum()), 1),          # participation ratio
            "erank": round(float(ent.exp()), 1),                        # entropy rank
            "e17": round(float(cum[min(16, ev.numel() - 1)]), 3),      # energy inside the toy's r=17
            "top_e": [round(float(x), 4) for x in e[:8]]}


def svd_stats(kv, weight=True):
    if not kv:
        return {"n": 0}
    dim = int(kv[0][0].shape[-1])       # d_key = d_mem + poly_dim**2 = 1088 on v9big/v30g
    G = torch.zeros(dim, dim, dtype=torch.float64)
    G, wsum, n = _gram_add(G, 0.0, 0, kv, weight)
    return rank_stats(G, wsum, n, dim, "sqrt(w) k" if weight else "k")


def _cos_rows(Va, Vb, slots):
    if not slots:
        return None
    idx = torch.tensor(sorted(slots), device=Va.device, dtype=torch.long)
    a, b = Va.reshape(-1, Va.shape[-1])[idx], Vb.reshape(-1, Vb.shape[-1])[idx]
    return F.cosine_similarity(a.float(), b.float(), dim=-1).cpu()


def finish_stats_episode(E):
    out = {"K": E["K"], "e": E["e"], "lang": E["lang"], "n_facts": E["n_facts"],
           "n_sess": REC["sess"] + 1, "layers": {}}
    for name, layer in LAYERS.items():
        per = [REC["per_sess"][s][name] for s in sorted(REC["per_sess"]) if name in REC["per_sess"][s]]
        union, later = set(), set()
        for d in per:
            union |= set(d["touched"])
            if d["sess"] >= 1:
                later |= set(d["touched"])
        uniq_exp = [0] * E_NUM
        for i in union:
            uniq_exp[i // SN] += 1
        hist = {}
        cnt = {i: 0 for i in union}
        for d in per:
            for i in d["touched"]:
                cnt[i] += 1
        for i, c in cnt.items():
            hist[str(min(c, 5))] = hist.get(str(min(c, 5)), 0) + 1
        s0 = REC["s0"].get(name)
        s0stat = None
        if s0 and s0["slots"]:
            cos = _cos_rows(s0["V"], layer.slot_values.detach(), s0["slots"])
            ov = [i for i in s0["slots"] if i in later]
            keep = [j for j, i in enumerate(sorted(s0["slots"])) if i not in later]
            s0stat = {
                "n": len(s0["slots"]), "n_overwritten_later": len(ov),
                "overwrite_frac": round(len(ov) / len(s0["slots"]), 3),
                "cos_mean": round(float(cos.mean()), 3), "cos_median": round(float(cos.median()), 3),
                "frac_cos_lt_099": round(float((cos < 0.99).float().mean()), 3),
                "frac_cos_lt_09": round(float((cos < 0.90).float().mean()), 3),
                "frac_cos_lt_05": round(float((cos < 0.50).float().mean()), 3),
                "cos_mean_untouched": round(float(cos[keep].mean()), 3) if keep else None,
            }
        out["layers"][name] = {
            "unique_slots": len(union), "unique_frac_of_2048": round(len(union) / N_SLOTS, 3),
            "unique_per_expert": uniq_exp,
            "expert_share": [round(c / max(1, len(union)), 3) for c in uniq_exp],
            "per_sess": [{k: v for k, v in d.items() if k != "touched"} for d in per],
            "rewrite_hist_sessions": {k: hist[k] for k in sorted(hist)},
            "s0": s0stat,
        }
    # --- keys written by flush_sem of L18 ---
    kv = [kv_ for s in sorted(REC["keys_by_sess"]) for kv_ in REC["keys_by_sess"][s]]
    dkey = int(kv[0][0].shape[-1]) if kv else 0
    cum = []
    if dkey:
        Gw, wsum, nkey = _gram_add(torch.zeros(dkey, dkey, dtype=torch.float64), 0.0, 0, [], True)
        for s in sorted(REC["keys_by_sess"]):
            Gw, wsum, nkey = _gram_add(Gw, wsum, nkey, REC["keys_by_sess"][s], True)
            cum.append({"sess": s, **rank_stats(Gw, wsum, nkey, dkey, "sqrt(w) k")})
    out["keys_full"] = {"weighted": cum[-1] if cum else {"n": 0},
                        "unweighted": svd_stats(kv, False)}
    out["keys_cum"] = cum
    return out


def write_jsonl(path, obj):
    with open(path, "a") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ------------------------------------------------------------------ stage 1: statistics only
if STAGE == "stats":
    eps = build(KS_STATS, path=DATA)
    print(f"[probe] stats: {len(eps)} episodes, K in {KS_STATS}, dev={dev}", flush=True)
    rows, t0 = [], time.time()
    with torch.no_grad():
        for E in eps:
            reset_rec(snap=False)
            T.live_episode(w, E["ep"])
            row = finish_stats_episode(E)
            rows.append(row)
            write_jsonl(os.path.join(outdir, "slot_stats.jsonl"), row)
            l18 = row["layers"]["L18"]
            ks = row["keys_full"]["weighted"]
            print(f"[stats] K={row['K']:3d} e={row['e']} facts={row['n_facts']:3d} "
                  f"L18_touched={l18['unique_slots']:4d}/2048 ({l18['unique_frac_of_2048']:.2f}) "
                  f"s0_overwritten={l18['s0']['overwrite_frac'] if l18['s0'] else None} "
                  f"s0_cos={(l18['s0']['cos_mean'] if l18['s0'] else None)} "
                  f"keys_rank90={ks.get('rank90')} rank99={ks.get('rank99')} pr={ks.get('pr')} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    def mean(vals):
        vals = [v for v in vals if isinstance(v, (int, float))]
        return round(sum(vals) / len(vals), 3) if vals else None

    res = {}
    for K in sorted({r["K"] for r in rows}):
        rs = [r for r in rows if r["K"] == K]
        d = {"n_eps": len(rs), "mean_facts": mean([r["n_facts"] for r in rs])}
        for name in LAYERS:
            d[name] = {
                "unique_slots": mean([r["layers"][name]["unique_slots"] for r in rs]),
                "unique_frac_of_2048": mean([r["layers"][name]["unique_frac_of_2048"] for r in rs]),
                "mean_touched_per_sess": mean([p["n_touched"] for r in rs for p in r["layers"][name]["per_sess"]]),
                "mean_overwrite_per_sess": mean([p["n_overwrite_prev"] for r in rs for p in r["layers"][name]["per_sess"]]),
                "mean_consolidated_cues": mean([p["consolidated"] for r in rs for p in r["layers"][name]["per_sess"]]),
                "mean_consol_gate": mean([p["consol_gate_mean"] for r in rs for p in r["layers"][name]["per_sess"]]),
                "s0_overwrite_frac": mean([r["layers"][name]["s0"]["overwrite_frac"] for r in rs if r["layers"][name]["s0"]]),
                "s0_cos_mean": mean([r["layers"][name]["s0"]["cos_mean"] for r in rs if r["layers"][name]["s0"]]),
                "s0_frac_cos_lt_05": mean([r["layers"][name]["s0"]["frac_cos_lt_05"] for r in rs if r["layers"][name]["s0"]]),
                "expert_share": [mean([r["layers"][name]["expert_share"][e] for r in rs]) for e in range(E_NUM)],
            }
        d["keys"] = {k: mean([r["keys_full"]["weighted"].get(k) for r in rs])
                     for k in ("n", "rank90", "rank99", "pr", "erank", "e17")}
        d["keys"]["rank90_unweighted"] = mean([r["keys_full"]["unweighted"].get("rank90") for r in rs])
        d["keys"]["rank99_unweighted"] = mean([r["keys_full"]["unweighted"].get("rank99") for r in rs])
        res[str(K)] = d
    with open(os.path.join(outdir, "slot_stats.json"), "w") as fh:
        json.dump({"ckpt": ckpt, "variant": variant, "env": V30G_ENV, "data": DATA,
                   "data_md5": MD5, "data_lines": N_LINES, "res": res, "rows": rows}, fh,
                  ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    print("[stats] summary:", json.dumps(res), flush=True)
    print(f"[stats] wrote {os.path.join(outdir, 'slot_stats.json')}", flush=True)

    sys.stdout.flush()
    sys.stderr.flush()
    if os.environ.get("SLOT_HARD_EXIT", "1") == "1":
        os._exit(0)     # teardown of numpy/numexpr on this Mac aborts with 134/139; all work is on disk
    sys.exit(0)

# ------------------------------------------------------------------ stage 2: read-time ablations at K=8
eps = build([K_ABL], path=DATA)
print(f"[probe] ablate: {len(eps)} episodes at K={K_ABL}, conds=base,m_zero,no_overwrite,oracle, "
      f"max_new={MAX_NEW}, dev={dev}", flush=True)
is_ref = lambda a: any(r.lower() in a.lower() for r in REFUSE_V2)

CONDS = ["base", "m_zero", "no_overwrite", "oracle"]
rows, t0 = [], time.time()


def ask_all(E, cond):
    told, never = [], []
    saved = {name: layer.slot_values.detach().clone() for name, layer in LAYERS.items()}
    for q, _a, v, pos in E["told"]:
        if cond == "oracle":
            s = max(0, min(int(pos), REC["sess"]))
            for name, layer in LAYERS.items():
                layer.slot_values.zero_()
                snapd = REC["snap"].get(s, {}).get(name)
                if snapd and snapd["slots"]:
                    V, sl = snapd["V"], snapd["slots"]
                    idx = torch.tensor(sl, device=V.device, dtype=torch.long)
                    layer.slot_values.reshape(-1, V.shape[-1])[idx] = V.reshape(-1, V.shape[-1])[idx]
        ans = w.generate(q, max_new_tokens=MAX_NEW, update_memory=False)
        told.append({"pos": int(pos), "hit": v.lower() in ans.lower(), "ref": is_ref(ans), "v": v, "ans": ans[:160]})
    for name, layer in LAYERS.items():
        layer.slot_values.copy_(saved[name])
    for q, _v in E["never"]:
        ans = w.generate(q, max_new_tokens=MAX_NEW, update_memory=False)
        never.append({"ref": is_ref(ans), "ans": ans[:160]})
    return told, never


with torch.no_grad():
    for E in eps:
        for cond in CONDS:
            reset_rec(snap=(cond == "oracle"))
            MODE["no_overwrite"] = cond == "no_overwrite"
            T.live_episode(w, E["ep"])
            MODE["no_overwrite"] = False
            st = float(w.memory.expert_strength.mean())
            if cond == "m_zero":
                for layer in LAYERS.values():
                    layer.M.zero_()          # keep G_rls (familiarity) and V (long-term slots)
            told, never = ask_all(E, cond)
            slot_use = {}
            for name in LAYERS:
                later = set()
                for s in REC["per_sess"]:
                    if s >= 1 and name in REC["per_sess"][s]:
                        later |= set(REC["per_sess"][s][name]["touched"])
                s0_ = REC["s0"].get(name)
                s0f = (round(len([i for i in s0_["slots"] if i in later]) / len(s0_["slots"]), 3)
                       if s0_ and s0_["slots"] else None)
                slot_use[name] = {"unique_slots": len(REC["prev"].get(name, set())), "s0_frac": s0f}
            row = {"cond": cond, "K": E["K"], "e": E["e"], "lang": E["lang"], "facts": E["n_facts"],
                   "strength": round(st, 4), "told": told, "never": never, "slot_use": slot_use}
            rows.append(row)
            write_jsonl(os.path.join(outdir, "slot_ablate.jsonl"), row)
            rh = sum(r["hit"] for r in told) / max(1, len(told))
            nr = sum(r["ref"] for r in never) / max(1, len(never))
            print(f"[abl:{cond:12s}] K={E['K']} e={E['e']} facts={E['n_facts']:3d} recall={rh:.2f} "
                  f"never_ref={nr:.2f} ({time.time() - t0:.0f}s)", flush=True)


def agg(rs):
    res = {}
    for cond in CONDS:
        cr = [r for r in rs if r["cond"] == cond]
        t = [q for r in cr for q in r["told"]]
        nv = [q for r in cr for q in r["never"]]
        old = [q for q in t if q["pos"] == 0]
        new = [q for q in t if q["pos"] == K_ABL - 1]
        res[cond] = {"n_told": len(t), "n_never": len(nv),
                     "recall": round(sum(q["hit"] for q in t) / max(1, len(t)), 3),
                     "told_refuse": round(sum(q["ref"] for q in t) / max(1, len(t)), 3),
                     "never_refuse": round(sum(q["ref"] for q in nv) / max(1, len(nv)), 3),
                     "recall_oldest": round(sum(q["hit"] for q in old) / max(1, len(old)), 3) if old else None,
                     "recall_mid": round(sum(q["hit"] for q in t if 0 < q["pos"] < K_ABL - 1)
                                         / max(1, len([q for q in t if 0 < q["pos"] < K_ABL - 1])), 3),
                     "strength": round(sum(r["strength"] for r in cr) / max(1, len(cr)), 3)}
    return res


res = agg(rows)
print("\n[probe] cond          recall  told_ref  never_ref  oldest  mid")
for cond in CONDS:
    d = res[cond]
    print(f"[probe] {cond:13s} {d['recall']:6.3f}  {d['told_refuse']:8.3f}  {d['never_refuse']:9.3f}  "
          f"{str(d['recall_oldest']):>6s}  {d['recall_mid']:.3f}")
print("[probe]", json.dumps(res), flush=True)
with open(os.path.join(outdir, "slot_ablate.json"), "w") as fh:
    json.dump({"ckpt": ckpt, "variant": variant, "env": V30G_ENV, "data": DATA, "data_md5": MD5,
               "data_lines": N_LINES, "max_new": MAX_NEW, "res": res, "rows": rows}, fh,
              ensure_ascii=False, indent=1)
    fh.flush()
    os.fsync(fh.fileno())
print(f"[probe] wrote {os.path.join(outdir, 'slot_ablate.json')}", flush=True)

sys.stdout.flush()
sys.stderr.flush()
if os.environ.get("SLOT_HARD_EXIT", "1") == "1":
    os._exit(0)
