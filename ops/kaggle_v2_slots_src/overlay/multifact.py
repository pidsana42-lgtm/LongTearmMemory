"""Multi-fact memory episodes + capacity check (v5e).

Episodes are built from dataset/multifact_{split}.jsonl (Gemma-written chat messages packing several facts, one
recall question per fact). EVERY fact is asked, so overwriting an earlier fact always costs loss. A curriculum cap
on the number of facts grows during training (2 -> 4 -> 8); above one scenario, two scenarios are told in two
sessions (with a time gap) and all facts of both are asked.

capacity_check reports fact-level recall bucketed by how many facts were in memory:
  mf_1, mf_2_3, mf_4_5, mf_6_8   (exact value substring in the answer, held-out phrasings from gemma-4-31b)
"""
from __future__ import annotations
import os

import json
import random

import torch

MULTIFACT: list = []
FORMS = ("paraphrase", "cross", "indirect")
FORM_P = {"p": 0.6}   # training: chance a fact is asked in a different form (meaning, not the told sentence)
RETELL_P = {"p": 0.5}  # training: chance the scenario is TOLD in other words / the other language (invariance:
                       # whatever the wording, the same memory and the same answers must come out)
MNC: list = []        # memory != context episodes (aggregate / implicit / update across several chats)
CAP = {"n": 8}   # current curriculum cap on facts per episode (set by the training loop)
BUCKETS = (("mf_1", 1, 1), ("mf_2_3", 2, 3), ("mf_4_5", 4, 5), ("mf_6_8", 6, 8))


def load_multifact(path: str) -> list:
    out = []
    for line in open(path, encoding="utf-8"):
        s = json.loads(line)
        if s.get("facts") and s.get("messages"):
            out.append(s)
    return out


def curriculum_cap(step: int, steps: int) -> int:
    f = step / max(1, steps)
    return 2 if f < 0.2 else 4 if f < 0.45 else 8


def _ask(f: dict, rng: random.Random, form: str | None = None) -> tuple:
    """One recall item for fact f: the direct question, or (training) a random paraphrase / cross-language /
    indirect-use form when the data has them. form='direct'|'paraphrase'|... forces one (evaluation)."""
    forms = f.get("forms") or {}
    if form is None:
        form = rng.choice([k for k in FORMS if k in forms]) if forms and rng.random() < FORM_P["p"] else "direct"
    if form != "direct" and form in forms:
        return forms[form]["q"], forms[form]["a"], f["value"]
    return f["question"], f["answer"], f["value"]


def _telling(sc: dict, rng: random.Random, train: bool) -> list:
    rt = sc.get("retell") or {}
    if train and rt and rng.random() < RETELL_P["p"]:
        return list(rt[rng.choice(sorted(rt))])
    return list(sc["messages"])


def _episode(scs: list, rng: random.Random, form: str | None = None) -> dict:
    sessions, qa = [], []
    for i, sc in enumerate(scs):
        sessions.append({"msgs": _telling(sc, rng, form is None), "gap": 0 if i == 0 else rng.choice([0, 1, 3])})
        qa += [_ask(f, rng, form) for f in sc["facts"] if form in (None, "direct") or form in (f.get("forms") or {})]
    rng.shuffle(qa)
    nt = [(x["question"], x["answer"], sc["facts"][x["near_fact_idx"]]["value"]) for sc in scs for x in sc.get("never_told", [])
          if 0 <= x.get("near_fact_idx", -1) < len(sc["facts"])]   # v21 near-miss (training data only)
    return {"sessions": sessions, "qa": qa, "multifact": True, **({"never_told": nt} if nt else {})}


def multifact_episode(rng: random.Random, data: list | None = None, cap: int | None = None) -> dict:
    data = data or MULTIFACT
    cap = cap or CAP["n"]
    lo, hi = int(os.environ.get("LONG_EP_MIN", 0)), int(os.environ.get("LONG_EP_MAX", 0))
    long_p = float(os.environ.get("LONG_EP_PROB", "1.0"))
    if hi > 0 and rng.random() < long_p:   # v32 + v2 mixed-load curriculum: mix long episodes with short K=1..2 episodes
        target = rng.randint(lo, hi)
        first = rng.choice(data); lang = first.get("lang")
        scs, qs, vs = [first], {f["question"].strip().lower() for f in first["facts"]}, {f["value"].strip().lower() for f in first["facts"]}
        for s in rng.sample(data, min(len(data), 400)):
            if sum(len(x["facts"]) for x in scs) >= target:
                break
            if s is first or s.get("lang") != lang:
                continue
            sq = {f["question"].strip().lower() for f in s["facts"]}; sv = {f["value"].strip().lower() for f in s["facts"]}
            if sq & qs or sv & vs:
                continue
            scs.append(s); qs |= sq; vs |= sv
        return _episode(scs, rng)
    first = rng.choice([s for s in data if s["n"] <= cap] or data)
    scs = [first]
    room = cap - len(first["facts"])
    if room >= 1 and rng.random() < 0.4:   # a second chat, told later: facts from both must survive
        more = [s for s in data if len(s["facts"]) <= room and s is not first]
        if more:
            scs.append(rng.choice(more))
    return _episode(scs, rng)


@torch.no_grad()
def capacity_check(w, data: list, n_per_bucket: int = 12, seed: int = 99, max_new_tokens: int = 32) -> dict:
    """Fact-level recall by number of facts in memory; also the fraction answered 'never told' (lost facts)."""
    from train_v4 import live_episode
    rng = random.Random(seed)
    out, samples = {}, []
    for key, lo, hi in BUCKETS:
        pool = [s for s in data if lo <= s["n"] <= hi]
        if not pool:
            continue
        hit = tot = 0
        for sc in rng.sample(pool, min(n_per_bucket, len(pool))):
            ep = _episode([sc], rng)
            live_episode(w, ep)
            for q, _, v in ep["qa"]:
                ans = w.generate(q, max_new_tokens=max_new_tokens, update_memory=False)
                hit += int(v.lower() in ans.lower())
                tot += 1
                if len(samples) < 6 and rng.random() < 0.15:
                    samples.append({"bucket": key, "q": q, "want": v, "got": ans[:80]})
        out[key] = round(hit / max(1, tot), 3)
    # recall by question FORM (all fact counts pooled): same facts asked with other words / language / indirectly
    if any(f.get("forms") for s in data for f in s["facts"]):
        pool = rng.sample(data, min(4 * n_per_bucket, len(data)))
        for form in ("direct",) + FORMS:
            hit = tot = 0
            for sc in pool:
                ep = _episode([sc], random.Random(seed), form)
                if not ep["qa"]:
                    continue
                live_episode(w, ep)
                for q, _, v in ep["qa"]:
                    ans = w.generate(q, max_new_tokens=max_new_tokens + 32 * (form == "indirect"), update_memory=False)
                    hit += int(v.lower() in ans.lower())
                    tot += 1
            out[f"form_{form}"] = round(hit / max(1, tot), 3)
    w.memory.reset_memory()
    out["mf_samples"] = samples
    return out


# hand-written exact questions on 4 natural fusion-test conversations (v5b: 0/9) -- the failure that started v5e
NATURAL_PROBES = {0: [("โปรเจกต์ของผมใช้ภาษาอะไร", "TypeScript"), ("โปรเจกต์ของผมรันเทสต์ด้วยอะไร", "Vitest"),
                      ("ผมใช้ Node.js เวอร์ชันอะไร", "20.11")],
                  1: [("How much am I saving for my trip?", "4,000"), ("Where am I going on my trip?", "Tokyo")],
                  3: [("What torch version do I use?", "2.3"), ("What GPU do I use?", "A100")],
                  5: [("What kind of plant is Barnaby?", "Fiddle Leaf"), ("What kind of plant is Monty?", "Monstera")]}


@torch.no_grad()
def natural_probe_check(w, fusion_test: str = "dataset/fusion_test_all.jsonl") -> dict:
    from eval_fusion_mem import select
    from train_v4 import live_episode
    convs = select(fusion_test, 6)
    hit = tot = 0
    rows = []
    for ci, qs in NATURAL_PROBES.items():
        msgs = [m for s in convs[ci]["memory_sessions"] for m in s if isinstance(m, str)]
        live_episode(w, {"sessions": [{"msgs": msgs, "gap": 0}]})
        for q, want in qs:
            a = w.generate(q, max_new_tokens=32, update_memory=False)
            ok = want.lower() in a.lower()
            hit += ok
            tot += 1
            rows.append({"q": q, "want": want, "got": a[:100], "ok": ok})
    w.memory.reset_memory()
    return {"natural_probe": round(hit / max(1, tot), 3), "natural_probe_rows": rows}


def load_mnc(path: str) -> list:
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def mnc_episode(rng: random.Random, data: list | None = None) -> dict:
    """Memory != context: several separate chats (consolidated one by one, with day gaps), then ONE question that
    needs integration / inference / the latest value. Trained on the ideal answer."""
    ep = rng.choice(data or MNC)
    sessions = [{"msgs": list(s), "gap": 0 if i == 0 else rng.choice([0, 1, 2, 3])} for i, s in enumerate(ep["sessions"])]
    return {"sessions": sessions, "qa": [(ep["question"], ep["answer"], ep["must"][0])], "multifact": True,
            "final_gap": rng.choice([0, 1, 3])}
