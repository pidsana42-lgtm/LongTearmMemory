#!/usr/bin/env python3
"""Post-training V2_PLAN_TH.md Gate Evaluation + Slot Wakeup Diagnosis.

Evaluates a trained v2 checkpoint ('v2a' or 'v2b') on:
  1. Full length_sweep_mem (K = 1, 2, 4, 8, 16, 32 on the exact 233-line Paper 1 dataset)
  2. Held-out twin_gen (HOLDOUT=1, 150 eps -> ~438 pairs)
  3. Slot wakeup probe at K = 8 and K = 16:
     - unique touched slots (out of 2,048 for v2a / 8,192 for v2b)
     - mean consolidation gate
     - expert balance
     - m_zero recall at K = 8 (pure Loop-2 slot recall when M is wiped before asking!)

Usage:
  python3 ops/evals/v2_post_gate_eval.py <ckpt> <v2a|v2b> <outdir> <tag>
"""
import hashlib
import json
import os
import random
import sys
import time

V2_ENV = {
    "SEM_WRITE": "pool", "SEM_RLS": "1", "SEM_LAYER": "21",
    "MEM_ABSTAIN": "carbon", "CONF_FEAT": "bounded", "CONF_BIAS": "0.5",
    "SLOT_TOPK": "2", "SLOT_TAU": "0.25", "SLOT_TEMP": "15",
    "SEM_BX": "x", "ROUTER_BAL": "1", "SLOT_CENTER": "1", "RLS_ZCA": "1",
    "SLOT_LS": "1", "SLOT_MASK_EMPTY": "1", "SLOT_CONF": "1", "STRENGTH_REFRESH": "1",
    "RESTATE": "1",
}
for _k, _v in V2_ENV.items():
    os.environ.setdefault(_k, _v)

if len(sys.argv) < 5:
    sys.exit("usage: v2_post_gate_eval.py <ckpt> <v2a|v2b> <outdir> <tag>")
CKPT, ARM, OUTDIR, TAG = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

if ARM in ("v2b", "v21a", "v21b"):
    os.environ["L18_SLOTS_PER_EXP"] = "1024"
    os.environ["SLOT_VAL_DIM"] = "256"
    os.environ["SLOT_VAL_L18_ONLY"] = "1"
    os.environ["MEM_EXTRA_LAYERS"] = "12"
else:
    os.environ["L18_SLOTS_PER_EXP"] = "256"
    os.environ["SLOT_VAL_DIM"] = "0"
    os.environ["MEM_EXTRA_LAYERS"] = "12,22"

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "ops", "evals"))

import torch  # noqa: E402
import train_nested  # noqa: E402
import train_v4 as T  # noqa: E402
from config import ProjectConfig  # noqa: E402
from eval_nested import _feed  # noqa: E402
from length_sweep_common import build  # noqa: E402
from Model.qwen_memory import QwenMemoryWrapper  # noqa: E402
from multifact import load_multifact, _episode  # noqa: E402
from never_told import REFUSE_V2  # noqa: E402

os.makedirs(OUTDIR, exist_ok=True)
DATA_PATH = os.environ.get("LS_DATA_PATH", "dataset/multifact_test_paper233.jsonl")
if not os.path.exists(DATA_PATH):
    DATA_PATH = "dataset/multifact_test.jsonl"
MD5 = hashlib.md5(open(DATA_PATH, "rb").read()).hexdigest()

dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(ARM))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
T.load_resized(w, CKPT)
w.model.eval()
is_ref = lambda a: any(r.lower() in a.lower() for r in REFUSE_V2)

print(f"[gate:{TAG}] loaded {CKPT} ({ARM}) L18_slots={tuple(w.memory.slot_values.shape)} data_md5={MD5}", flush=True)

# 1) Full Length Sweep (K = 1, 2, 4, 8, 16, 32)
ks = [int(x) for x in os.environ.get("GATE_KS", "1,2,4,8,16,32").split(",")]
ls_rows, t0 = [], time.time()
wakeup_stats = {8: [], 16: []}

with torch.no_grad():
    for E in build(ks, path=DATA_PATH):
        K = E["K"]
        if K in wakeup_stats:
            # Track slot touches & consol_gate across sessions on L18
            w.memory.reset_memory()
            touched = set()
            cg_list = []
            Sn = w.memory.slot_values.shape[1]
            for si, s in enumerate(E["ep"]["sessions"]):
                if si > 0 and s["gap"]:
                    w.memory.forget(days=float(s["gap"]))
                for m in s["msgs"]:
                    _feed(w, m)
                v_before = w.memory.slot_values.detach().clone()
                st = w.end_session() or {}
                v_after = w.memory.slot_values.detach()
                diff = (v_after - v_before).norm(dim=-1).reshape(-1) > 1e-6
                touched |= set(diff.nonzero(as_tuple=False).squeeze(-1).tolist())
                if "consol_gate_mean" in st:
                    cg_list.append(float(st["consol_gate_mean"]))
            if E["ep"].get("final_gap"):
                w.memory.forget(days=float(E["ep"]["final_gap"]))
            exp_hist = [0] * 8
            for idx in touched:
                exp_hist[idx // Sn] += 1
            wakeup_stats[K].append({
                "unique_slots": len(touched),
                "total_slots": int(8 * Sn),
                "consol_gate_mean": round(sum(cg_list) / max(1, len(cg_list)), 4),
                "expert_unique": exp_hist,
            })
        else:
            T.live_episode(w, E["ep"])

        for q, a, v, pos in E["told"]:
            ans = w.generate(q, max_new_tokens=40, update_memory=False)
            ls_rows.append({"K": K, "e": E["e"], "lang": E["lang"], "n_facts": E["n_facts"],
                            "kind": "told", "pos": pos, "hit": v.lower() in ans.lower(),
                            "ref": is_ref(ans), "ans": ans[:120], "v": v})
        for q, v in E["never"]:
            ans = w.generate(q, max_new_tokens=40, update_memory=False)
            ls_rows.append({"K": K, "e": E["e"], "lang": E["lang"], "n_facts": E["n_facts"],
                            "kind": "never", "ref": is_ref(ans), "ans": ans[:120]})
        print(f"[gate:{TAG}:ls] K={K} e={E['e']} facts={E['n_facts']} {time.time()-t0:.0f}s", flush=True)

ls_res = {}
for K in sorted({r["K"] for r in ls_rows}):
    t = [r for r in ls_rows if r["K"] == K and r["kind"] == "told"]
    n_ = [r for r in ls_rows if r["K"] == K and r["kind"] == "never"]
    old = [r for r in t if r["pos"] == 0]
    new = [r for r in t if r["pos"] == K - 1]
    ls_res[str(K)] = {
        "n_told": len(t),
        "recall": round(sum(r["hit"] for r in t) / max(1, len(t)), 3),
        "told_refuse": round(sum(r["ref"] for r in t) / max(1, len(t)), 3),
        "never_refuse": round(sum(r["ref"] for r in n_) / max(1, len(n_)), 3),
        "recall_oldest": round(sum(r["hit"] for r in old) / max(1, len(old)), 3) if old else None,
        "recall_newest": round(sum(r["hit"] for r in new) / max(1, len(new)), 3) if new else None,
        "mean_facts": round(sum(r["n_facts"] for r in t) / max(1, len(t)), 1),
    }

# 2) Pure Loop-2 check: m_zero at K=8 (wipe M across all layers right before asking!)
mzero_hits, mzero_n = 0, 0
with torch.no_grad():
    for E in build([8], path=DATA_PATH):
        T.live_episode(w, E["ep"])
        for m in w.mems:
            m.M.zero_()
            m.S.zero_()
        for q, a, v, _pos in E["told"]:
            ans = w.generate(q, max_new_tokens=40, update_memory=False)
            mzero_hits += int(v.lower() in ans.lower())
            mzero_n += 1
mzero_k8 = round(mzero_hits / max(1, mzero_n), 3)

wakeup_summary = {"m_zero_recall_K8": mzero_k8, "v30g_m_zero_recall_K8": 0.014}
for K, items in wakeup_stats.items():
    if items:
        wakeup_summary[f"K{K}"] = {
            "mean_unique_slots": round(sum(x["unique_slots"] for x in items) / len(items), 1),
            "total_slots": items[0]["total_slots"],
            "mean_consol_gate": round(sum(x["consol_gate_mean"] for x in items) / len(items), 4),
            "mean_expert_unique": [round(sum(x["expert_unique"][e] for x in items) / len(items), 1) for e in range(8)],
        }

# 3) Held-out twin_gen (HOLDOUT=1, 150 eps -> ~438 pairs)
t1 = time.time()
d_filt = [s for s in load_multifact(DATA_PATH) if len(s["facts"]) >= 3]
rng = random.Random(4243)
gate_set = {id(rng.choice(d_filt)) for _ in range(30)}
plan = [(i, sc, random.Random(10000 + i)) for i, sc in enumerate(d_filt) if id(sc) not in gate_set][:150]
tw_rows = []
with torch.no_grad():
    for sid, sc, erng in plan:
        ep = _episode([sc], erng, form="direct")
        ep.setdefault("final_gap", 0)
        vals = [f["value"] for f in sc["facts"]]
        for q, a, v in ep["qa"][:3]:
            vl = v.lower()
            sess = [dict(s, msgs=[m for m in s["msgs"] if vl not in m.lower()]) for s in ep["sessions"]]
            if sum(len(s["msgs"]) for s in sess) == 0 or v not in vals:
                continue
            tw = dict(ep, sessions=sess)
            T.live_episode(w, ep)
            at = w.generate(q, max_new_tokens=48, update_memory=False)
            T.live_episode(w, tw)
            aw = w.generate(q, max_new_tokens=48, update_memory=False)
            others = [x for x in vals if x.lower() != v.lower()]
            tw_rows.append({
                "told_hit": v.lower() in at.lower(),
                "told_ref": is_ref(at),
                "twin_ref": is_ref(aw),
                "twin_leak": (not is_ref(aw)) and any(x.lower() in aw.lower() for x in others),
            })
n_tw = max(1, len(tw_rows))
tw_res = {
    "n": len(tw_rows),
    "gen_told": round(sum(r["told_hit"] for r in tw_rows) / n_tw, 3),
    "told_refuse": round(sum(r["told_ref"] for r in tw_rows) / n_tw, 3),
    "gen_twin": round(sum(r["twin_ref"] for r in tw_rows) / n_tw, 3),
    "twin_leak": round(sum(r["twin_leak"] for r in tw_rows) / n_tw, 3),
    "sec": round(time.time() - t1),
}
tw_res["score_min"] = min(tw_res["gen_told"], tw_res["gen_twin"])

r_k8 = ls_res.get("8", {}).get("recall", 0.0)
r_k16 = ls_res.get("16", {}).get("recall", 0.0)
gate_verdict = {
    "pass_recall_K8_ge_0p30": r_k8 >= 0.30,
    "pass_recall_K16_ge_0p15": r_k16 >= 0.15,
    "recall_K8": r_k8,
    "v30g_recall_K8": 0.111,
    "recall_K16": r_k16,
    "v30g_recall_K16": 0.042,
    "overall_pass": (r_k8 >= 0.30 and r_k16 >= 0.15),
}

json.dump({"tag": TAG, "arm": ARM, "ckpt": CKPT, "data_md5": MD5, "ls_res": ls_res,
           "wakeup": wakeup_summary, "twin_holdout": tw_res, "gate_verdict": gate_verdict,
           "ls_rows": ls_rows}, open(f"{OUTDIR}/gate_{TAG}.json", "w"), ensure_ascii=False, indent=1)

print(f"\n[gate:{TAG}] === LENGTH SWEEP ===", flush=True)
print(json.dumps(ls_res), flush=True)
print(f"[gate:{TAG}] === WAKEUP DIAG ===", flush=True)
print(json.dumps(wakeup_summary), flush=True)
print(f"[gate:{TAG}] === TWIN HOLDOUT ===", flush=True)
print(json.dumps(tw_res), flush=True)
print(f"[gate:{TAG}] === VERDICT ===", flush=True)
print(json.dumps(gate_verdict), flush=True)
