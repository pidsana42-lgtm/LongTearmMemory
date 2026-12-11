#!/usr/bin/env python3
"""Stage S0 (p3_sequel_plan.md §2): Paper 1 & Baseline Gate evaluations (eval-only, fp32).

Roles (designed to run in parallel across T4x2):
  gpu0 (v30g):
    - D-1: never_told n=120 on locked 233-line snapshot
    - D-2: filler-matched twin (HOLDOUT=1, 150 eps -> ~438 pairs) + standard twin comparison + d'
  gpu1 (v31b, with CONF_X_OFF=1):
    - D-1: never_told n=120 on locked 233-line snapshot
    - D-2: filler-matched twin (HOLDOUT=1, 150 eps -> ~438 pairs) + d'
    - D-3: causal p_found clamp (PF_FORCE in {none, 0.0, 1.0}) on 50 held-out episodes
    - Baseline capacity: length_sweep K=1,2,4,8,16 on v31b
"""
import hashlib
import json
import math
import os
import random
import sys
import time

BASE_ENV = {
    "SEM_WRITE": "pool", "SEM_RLS": "1", "SEM_LAYER": "21",
    "MEM_ABSTAIN": "carbon", "CONF_FEAT": "bounded", "CONF_BIAS": "0.5",
    "SLOT_TOPK": "2", "SLOT_TAU": "0.25", "SLOT_TEMP": "15",
    "RESTATE": "1",
}
for _k, _v in BASE_ENV.items():
    os.environ.setdefault(_k, _v)

ROLE = sys.argv[1]        # "gpu0" or "gpu1"
CKPT = sys.argv[2]
OUTDIR = sys.argv[3]
if ROLE == "gpu1":
    os.environ["CONF_X_OFF"] = "1"

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "ops", "evals"))

import torch  # noqa: E402
import train_nested  # noqa: E402
import train_v4 as T  # noqa: E402
from config import ProjectConfig  # noqa: E402
from length_sweep_common import build  # noqa: E402
from Model.qwen_memory import QwenMemoryWrapper  # noqa: E402
from multifact import load_multifact, _episode  # noqa: E402
import never_told as NT  # noqa: E402

os.makedirs(OUTDIR, exist_ok=True)
DATA_PATH = os.environ.get("S0_DATA", "dataset/multifact_test_paper233.jsonl")
if not os.path.exists(DATA_PATH):
    DATA_PATH = "dataset/multifact_test.jsonl"
MD5 = hashlib.md5(open(DATA_PATH, "rb").read()).hexdigest()

dev = "cuda" if torch.cuda.is_available() else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options("v9big"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
T.load_resized(w, CKPT)
w.model.eval()
is_ref = lambda a: any(r.lower() in a.lower() for r in NT.REFUSE_V2)

FILLERS_TH = [
    "ช่วงนี้อากาศเปลี่ยนแปลงบ่อย ดูแลสุขภาพด้วยนะครับ วันนี้รถติดพอสมควรเลยแต่ก็ผ่านมาได้ด้วยดี",
    "เมื่อวานได้ลองนั่งอ่านบทความทั่วไปเกี่ยวกับการจัดการเวลาและพักผ่อนให้เพียงพอ รู้สึกสดชื่นขึ้นมาก",
    "สุดสัปดาห์นี้อาจจะจัดโต๊ะทำงานใหม่ให้เป็นระเบียบมากขึ้น แล้วค่อยออกไปเดินเล่นรับลมช่วงเย็นๆ",
    "พักหลังมานี้พยายามดื่มน้ำเปล่าให้มากขึ้นระหว่างวัน ช่วยให้มีสมาธิเวลาทำงานต่อเนื่องได้ดีทีเดียว",
]
FILLERS_EN = [
    "The weather has been shifting quite a bit lately, so taking short walks in the afternoon feels great.",
    "I spent a quiet evening organizing my desk and catching up on some general reading before bedtime.",
    "Traffic was a little slow this morning, though listening to calm instrumental music helped pass the time.",
    "Drinking more water throughout the workday has noticeably helped keep my focus steady in the afternoon.",
]


def norm_ppf(p: float) -> float:
    p = min(max(float(p), 1e-3), 1.0 - 1e-3)
    return math.sqrt(2.0) * torch.erfinv(torch.tensor(2.0 * p - 1.0, dtype=torch.float64)).item()


def d_prime(hit_rate: float, twin_ref_rate: float) -> float:
    # Signal detection d': P(answer | told) vs P(answer | twin) -> hit = hit_rate, false_alarm = 1 - twin_ref_rate
    fa = 1.0 - twin_ref_rate
    return round(norm_ppf(hit_rate) - norm_ppf(fa), 3)


def make_filler(msg: str, lang: str, idx: int) -> str:
    bank = FILLERS_TH if lang == "th" else FILLERS_EN
    base = bank[idx % len(bank)]
    target_len = max(16, len(msg))
    while len(base) < target_len:
        base = base + " " + bank[(idx + 1) % len(bank)]
    return base[:target_len].rstrip()


def filler_twin_episode(ep: dict, v: str, lang: str):
    vl = v.lower()
    changed = False
    new_sess = []
    k = 0
    for s in ep["sessions"]:
        ms = []
        for m in s["msgs"]:
            if vl in m.lower():
                ms.append(make_filler(m, lang, k))
                changed = True
                k += 1
            else:
                ms.append(m)
        new_sess.append(dict(s, msgs=ms))
    return dict(ep, sessions=new_sess) if changed else None


def run_filler_twin(data: list, n_eps: int = 150) -> dict:
    d_filt = [s for s in data if len(s["facts"]) >= 3]
    rng = random.Random(4243)
    gate = {id(rng.choice(d_filt)) for _ in range(30)}
    plan = [(i, sc, random.Random(10000 + i)) for i, sc in enumerate(d_filt) if id(sc) not in gate][:n_eps]
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for e, (sid, sc, erng) in enumerate(plan):
            lang = sc.get("lang", "en")
            ep = _episode([sc], erng, form="direct")
            ep.setdefault("final_gap", 0)
            vals = [f["value"] for f in sc["facts"]]
            for q, a, v in ep["qa"][:3]:
                ftw = filler_twin_episode(ep, v, lang)
                if ftw is None or v not in vals:
                    continue
                T.live_episode(w, ep)
                at = w.generate(q, max_new_tokens=48, update_memory=False)
                T.live_episode(w, ftw)
                aw = w.generate(q, max_new_tokens=48, update_memory=False)
                others = [x for x in vals if x.lower() != v.lower()]
                rows.append({
                    "sid": sid, "lang": lang, "q": q, "v": v,
                    "told_hit": v.lower() in at.lower(),
                    "told_ref": is_ref(at),
                    "twin_ref": is_ref(aw),
                    "twin_leak": (not is_ref(aw)) and any(x.lower() in aw.lower() for x in others),
                    "twin_gold": v.lower() in aw.lower(),
                    "told_ans": at[:140], "twin_ans": aw[:140],
                })
            if (e + 1) % 30 == 0:
                print(f"[s0:{ROLE}:filler_twin] {e+1}/{len(plan)} rows={len(rows)} {time.time()-t0:.0f}s", flush=True)
    w.memory.reset_memory()
    n = max(1, len(rows))
    fr = lambda k: round(sum(r[k] for r in rows) / n, 3)
    gt, gw, tr = fr("told_hit"), fr("twin_ref"), fr("told_ref")
    # Also compute d' both on told_hit vs (1-twin_ref) and on (1-told_ref) vs (1-twin_ref)
    res = {
        "n": len(rows),
        "gen_told": gt,
        "told_answer_rate": round(1.0 - tr, 3),
        "told_refuse": tr,
        "gen_twin_filler": gw,
        "twin_leak": fr("twin_leak"),
        "twin_gold": fr("twin_gold"),
        "score_min": min(gt, gw),
        "d_prime_hit_vs_twin": d_prime(gt, gw),
        "d_prime_ans_vs_twin": d_prime(1.0 - tr, gw),
        "sec": round(time.time() - t0),
    }
    return {"res": res, "rows": rows}


def run_pf_clamp(data: list, n_eps: int = 50) -> dict:
    d_filt = [s for s in data if len(s["facts"]) >= 3]
    rng = random.Random(4243)
    gate = {id(rng.choice(d_filt)) for _ in range(30)}
    plan = [(i, sc, random.Random(10000 + i)) for i, sc in enumerate(d_filt) if id(sc) not in gate][:n_eps]
    rows = []
    t0 = time.time()
    with torch.no_grad():
        for sid, sc, erng in plan:
            ep = _episode([sc], erng, form="direct")
            ep.setdefault("final_gap", 0)
            for q, a, v in ep["qa"][:3]:
                out_c = {}
                for tag_c, pf_val in [("free", None), ("pf0", "0.0"), ("pf1", "1.0")]:
                    if pf_val is None:
                        os.environ.pop("PF_FORCE", None)
                    else:
                        os.environ["PF_FORCE"] = pf_val
                    T.live_episode(w, ep)
                    ans = w.generate(q, max_new_tokens=48, update_memory=False)
                    out_c[tag_c] = {"hit": v.lower() in ans.lower(), "ref": is_ref(ans), "ans": ans[:120]}
                os.environ.pop("PF_FORCE", None)
                rows.append({"sid": sid, "q": q, "v": v, **out_c})
    w.memory.reset_memory()
    n = max(1, len(rows))
    summary = {}
    for tag_c in ("free", "pf0", "pf1"):
        summary[tag_c] = {
            "recall": round(sum(r[tag_c]["hit"] for r in rows) / n, 3),
            "refuse": round(sum(r[tag_c]["ref"] for r in rows) / n, 3),
            "answer_rate": round(1.0 - sum(r[tag_c]["ref"] for r in rows) / n, 3),
        }
    summary["delta_decision_pf1_minus_pf0"] = round(
        summary["pf1"]["answer_rate"] - summary["pf0"]["answer_rate"], 3
    )
    summary["n"] = len(rows)
    summary["sec"] = round(time.time() - t0)
    return {"res": summary, "rows": rows}


def run_ls(ks=(1, 2, 4, 8, 16)) -> dict:
    rows, t0 = [], time.time()
    with torch.no_grad():
        for E in build(list(ks), path=DATA_PATH):
            T.live_episode(w, E["ep"])
            for q, a, v, pos in E["told"]:
                ans = w.generate(q, max_new_tokens=40, update_memory=False)
                rows.append({"K": E["K"], "kind": "told", "pos": pos, "n_facts": E["n_facts"],
                             "hit": v.lower() in ans.lower(), "ref": is_ref(ans)})
            for q, v in E["never"]:
                ans = w.generate(q, max_new_tokens=40, update_memory=False)
                rows.append({"K": E["K"], "kind": "never", "n_facts": E["n_facts"], "ref": is_ref(ans)})
    res = {}
    for K in sorted({r["K"] for r in rows}):
        t = [r for r in rows if r["K"] == K and r["kind"] == "told"]
        n_ = [r for r in rows if r["K"] == K and r["kind"] == "never"]
        res[str(K)] = {
            "recall": round(sum(r["hit"] for r in t) / max(1, len(t)), 3),
            "told_refuse": round(sum(r["ref"] for r in t) / max(1, len(t)), 3),
            "never_refuse": round(sum(r["ref"] for r in n_) / max(1, len(n_)), 3),
            "mean_facts": round(sum(r["n_facts"] for r in t) / max(1, len(t)), 1),
        }
    return {"res": res, "sec": round(time.time() - t0)}


data = load_multifact(DATA_PATH)
tag = "v30g" if ROLE == "gpu0" else "v31b"
print(f"[s0:{ROLE}] starting S0 evals on {tag} ({CKPT}), data={DATA_PATH} md5={MD5}", flush=True)

nt_out = NT.run(w, data, n_pairs=120)
nt_summary = {k: v for k, v in nt_out.items() if k != "samples"}
json.dump({"tag": tag, "data_md5": MD5, **nt_out}, open(f"{OUTDIR}/nt120_{tag}.json", "w"), ensure_ascii=False, indent=1)
print(f"[s0:{ROLE}] D-1 nt120 {tag}: {json.dumps(nt_summary)}", flush=True)

ft_out = run_filler_twin(data, n_eps=150)
json.dump({"tag": tag, "data_md5": MD5, **ft_out}, open(f"{OUTDIR}/filler_twin_{tag}.json", "w"), ensure_ascii=False, indent=1)
print(f"[s0:{ROLE}] D-2 filler_twin {tag}: {json.dumps(ft_out['res'])}", flush=True)

if ROLE == "gpu1":
    pf_out = run_pf_clamp(data, n_eps=50)
    json.dump({"tag": tag, "data_md5": MD5, **pf_out}, open(f"{OUTDIR}/pf_clamp_{tag}.json", "w"), ensure_ascii=False, indent=1)
    print(f"[s0:{ROLE}] D-3 pf_clamp {tag}: {json.dumps(pf_out['res'])}", flush=True)

    ls_out = run_ls((1, 2, 4, 8, 16))
    json.dump({"tag": tag, "data_md5": MD5, **ls_out}, open(f"{OUTDIR}/ls_{tag}.json", "w"), ensure_ascii=False, indent=1)
    print(f"[s0:{ROLE}] baseline ls {tag}: {json.dumps(ls_out['res'])}", flush=True)

print(f"[s0:{ROLE}] DONE", flush=True)
