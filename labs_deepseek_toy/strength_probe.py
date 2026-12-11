#!/usr/bin/env python3
"""D0-a: is the capacity collapse partly an EVAL-ONLY artifact of expert_strength?

Facts from the code:
  * training never fades expert_strength — `_fade()` (train_v4.py:1091) only decays the grad-state M,
    `forget()` is never called in the training loop, so strength == 1.0 for every training step;
  * held-out eval DOES call it — live_episode (train_v4.py:1340) / eval_nested.py:78,88 call mem.forget(gap),
    which does `expert_strength *= exp(-0.02 * days)` (nested_memory.py:524);
  * consolidation never restores it (_consolidate_own / _consolidate_ls touch V only), so within an episode
    strength is a monotone function of total days elapsed — i.e. of the number of sessions K.

Measured on the exact episodes of length_sweep_common.build():
  K=1  (4 facts)  strength 1.000      K=8  (37 facts) 0.833
  K=2  (9 facts)  0.980               K=16 (75 facts) 0.691
  K=4  (18 facts) 0.945               K=32 (159 facts)0.422

At the read (nested_memory.py:848) y_med is scaled by that strength and then fused with the undecayed y_fast,
and ||y_med|| is also an abstain feature (c6) — so the highest-K episodes are exactly the ones where the model is
fed a long-term signal it was never trained on.

This script runs the same sweep twice on one checkpoint:
  base : unmodified (what the paper measured)
  fix  : expert_strength forced back to 1.0 after every forget()  (isolates ONLY the strength factor)
If recall at K=16/32 recovers, the published capacity curve is partly an artifact and must be re-measured.

Measurement == ops/evals/length_sweep_mem.py (so `base` is directly diffable against
ops/evals/lightning_final/evals/ls/mem_v30g.json):
  recall / told_refuse / never_refuse / recall_oldest / recall_newest / mean_facts per K,
  generate with max_new_tokens=40 (24 truncated RESTATE answers mid-sentence and depressed the base numbers).

Load safety: the v30g env flags are set as defaults BEFORE any project import, and the loaded memory modules are
asserted — `T.load_resized` uses load_state_dict(strict=False), so a missing SEM_WRITE / SEM_RLS / MEM_ABSTAIN
would drop those modules silently and every number below would be garbage.

Run (env defaults are applied in-script, no export needed):
  python3 "work by deepseek 4.1 flash/strength_probe.py" <ckpt> v9big out.json 8,16,32
Optional: PROBE_MAXNEW=40 to change the generation cap, PROBE_COND=base|fix to run a single condition.
"""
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ops", "evals"))

import torch  # noqa: E402

import train_nested  # noqa: E402
import train_v4 as T  # noqa: E402
from config import ProjectConfig, get_default_device  # noqa: E402
from length_sweep_common import build  # noqa: E402
from Model.qwen_memory import QwenMemoryWrapper  # noqa: E402
from never_told import REFUSE_V2  # noqa: E402

if len(sys.argv) < 4:
    sys.exit(__doc__.strip().splitlines()[-1])
ckpt, variant, out = sys.argv[1], sys.argv[2], sys.argv[3]
ks = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [8, 16, 32]
MAX_NEW = int(os.environ.get("PROBE_MAXNEW", "40"))    # 40 == length_sweep_mem.py; 24 truncated RESTATE answers
dev = os.environ.get("PROBE_DEV") or get_default_device()   # mps on this Mac; PROBE_DEV=cpu to force CPU
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
T.load_resized(w, ckpt)
w.model.eval()

mem = w.memory
print(f"[probe] env: " + " ".join(f"{k}={v}" for k, v in V30G_ENV.items()), flush=True)
print(f"[probe] loaded: sem={mem.sem!r} rls={getattr(mem, 'rls', None)} abstain={mem.abstain!r} "
      f"conf_feat={getattr(mem, 'conf_feat', None)!r} peers={len(getattr(mem, 'peers', ()))} "
      f"extra_layers={sorted(getattr(w, 'extra_memories', {}))}", flush=True)
assert getattr(mem, "rls", False), "SEM_RLS=1 did not take effect -> the RLS store was dropped by strict=False"
assert mem.sem == "pool", f"SEM_WRITE=pool did not take effect (sem={mem.sem!r}) -> semantic write was dropped"
assert mem.abstain == "carbon", f"MEM_ABSTAIN=carbon did not take effect (abstain={mem.abstain!r}) -> abstain head missing"
assert getattr(mem, "conf_feat", "") == "bounded", "CONF_FEAT=bounded did not take effect"
assert hasattr(mem, "G_rls") and hasattr(mem, "G_fam"), "RLS/familiarity buffers absent after load"

is_ref = lambda a: any(r.lower() in a.lower() for r in REFUSE_V2)   # same refusal test as length_sweep_mem

orig_forget = type(mem).forget
FIX = {"on": False, "calls": 0}


def patched_forget(self, days, fast_rate=0.05, slow_rate=0.02):
    orig_forget(self, days, fast_rate, slow_rate)
    # forget() recurses into peers itself, and every peer call re-enters this patched method, so restoring
    # self.expert_strength covers all layers of this wrapper.
    FIX["calls"] += 1
    if FIX["on"]:
        self.expert_strength.fill_(1.0)


type(mem).forget = patched_forget

DATA = os.environ.get("PROBE_DATA", "")   # paper's episodes came from the 233-line snapshot; dataset/multifact_test.jsonl has since changed
eps = [E for E in build(ks, **({"path": DATA} if DATA else {}))]
conds = [os.environ.get("PROBE_COND", "")] if os.environ.get("PROBE_COND") else ["base", "fix"]
print(f"[probe] {len(eps)} episodes, K in {ks}, conds={conds}, max_new={MAX_NEW}, dev={dev}", flush=True)


def run_cond(cond):
    FIX["on"] = cond == "fix"
    FIX["calls"] = 0
    rows, t0 = [], time.time()
    with torch.no_grad():
        for E in eps:
            for m in getattr(w, "mems", [w.memory]):
                m.expert_strength.fill_(1.0)      # reset_memory() in live_episode does this too; kept explicit
            T.live_episode(w, E["ep"])
            st = float(w.memory.expert_strength.mean())
            told = []
            for q, _a, v, pos in E["told"]:
                ans = w.generate(q, max_new_tokens=MAX_NEW, update_memory=False)
                told.append({"pos": pos, "hit": v.lower() in ans.lower(), "ref": is_ref(ans), "v": v, "ans": ans[:160]})
            never = []
            for q, _v in E["never"]:
                ans = w.generate(q, max_new_tokens=MAX_NEW, update_memory=False)
                never.append({"ref": is_ref(ans), "ans": ans[:160]})
            rows.append({"cond": cond, "K": E["K"], "e": E["e"], "lang": E["lang"], "facts": E["n_facts"],
                         "strength": round(st, 4), "told": told, "never": never})
            rh = sum(r["hit"] for r in told) / max(1, len(told))
            nr = sum(r["ref"] for r in never) / max(1, len(never))
            print(f"[{cond:4s}] K={E['K']:3d} e={E['e']} facts={E['n_facts']:3d} strength={st:.3f} "
                  f"recall={rh:.2f} never_ref={nr:.2f} ({time.time() - t0:.0f}s)", flush=True)
    if cond == "fix" and FIX["calls"] == 0:
        print("[probe] WARNING: forget() was never called -> the episodes have no session gaps and this probe cannot "
              "separate base from fix", flush=True)
    return rows


def agg(rows):
    res = {}
    for K in sorted({r["K"] for r in rows}):
        rs = [r for r in rows if r["K"] == K]
        t = [q for r in rs for q in r["told"]]
        nv = [q for r in rs for q in r["never"]]
        old = [q for q in t if q["pos"] == 0]
        new = [q for q in t if q["pos"] == K - 1]
        res[K] = {"n_told": len(t), "n_never": len(nv),
                  "recall": round(sum(q["hit"] for q in t) / max(1, len(t)), 3),
                  "told_refuse": round(sum(q["ref"] for q in t) / max(1, len(t)), 3),
                  "never_refuse": round(sum(q["ref"] for q in nv) / max(1, len(nv)), 3),
                  "recall_oldest": round(sum(q["hit"] for q in old) / max(1, len(old)), 3) if old else None,
                  "recall_newest": round(sum(q["hit"] for q in new) / max(1, len(new)), 3) if new else None,
                  "mean_facts": round(sum(r["facts"] for r in rs) / len(rs), 1),
                  "strength": round(sum(r["strength"] for r in rs) / len(rs), 3)}
    return res


all_rows, res = [], {}
for cond in conds:
    all_rows += run_cond(cond)
    res[cond] = agg([r for r in all_rows if r["cond"] == cond])

# sanity: the fix must actually raise strength back to 1.0, and base must actually fall at high K
for cond in conds:
    for K, v in res[cond].items():
        if cond == "fix" and K >= 2:
            assert v["strength"] > 0.999, f"fix did not restore strength at K={K} (got {v['strength']})"
        if cond == "base" and K >= 8 and v["strength"] > 0.999:
            print(f"[probe] WARNING: base strength is still 1.0 at K={K} -> no decay reached the read; "
                  f"base/fix comparison is meaningless", flush=True)

print("\n[probe] K  facts  strat  | base recall  never_ref | fix recall  never_ref | d_recall")
for K in sorted(res[conds[0]]):
    b = res["base"][K] if "base" in res else None
    f = res["fix"][K] if "fix" in res else None
    fmt = lambda d, f_="recall", n="never_refuse": ("%.2f" % d[f_]) if d else " -  "
    nfr = lambda d: ("%.2f" % d["never_refuse"]) if d else " -  "
    d = ("%+.2f" % (f["recall"] - b["recall"])) if (b and f) else " -  "
    print(f"[probe] {K:3d} {res[conds[0]][K]['mean_facts']:6.1f} {res[conds[0]][K]['strength']:.3f} | "
          f"{fmt(b)}        {nfr(b)}    | {fmt(f)}        {nfr(f)}    | {d}")

print("[probe]", json.dumps(res), flush=True)
with open(out, "w") as fh:      # closed before teardown: this Mac aborts with exit 134 during module unload
    json.dump({"ckpt": ckpt, "variant": variant, "env": V30G_ENV, "max_new": MAX_NEW, "data": DATA, "res": res,
               "rows": all_rows},
              fh, ensure_ascii=False, indent=1)
    fh.flush()
    os.fsync(fh.fileno())
print(f"[probe] wrote {out}", flush=True)
