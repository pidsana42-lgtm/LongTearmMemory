"""Length / capacity sweep (shared episode builder). One episode = K held-out scenarios of ONE language told one after
another (one session each, time gaps), so the user has K*~5 facts. Scenarios are picked so no question text and no value
repeats inside an episode (no contradictory facts). Probes per episode:
  told  : up to Q facts, spread over the scenarios; record the scenario index (0 = told first = oldest)
  never : up to Qn questions from scenarios NOT in the episode (same language) -> should be refused
Identical episodes for the memory model and the in-context baselines (deterministic seeds)."""
import os
import random
from multifact import load_multifact, _episode

KS = [1, 2, 4, 8, 16, 32]
N_EPS, Q, QN = 6, 12, 4


def build(ks=KS, n_eps=N_EPS, q=Q, qn=QN, path=None):
    if path is None:
        path = os.environ.get("LS_DATA_PATH", "dataset/multifact_test.jsonl")
    data = [s for s in load_multifact(path) if len(s["facts"]) >= 3]
    rng0 = random.Random(4243)
    gate = {id(rng0.choice(data)) for _ in range(30)}
    pool = [s for s in data if id(s) not in gate]
    by_lang = {}
    for s in pool:
        by_lang.setdefault(s.get("lang"), []).append(s)
    out = []
    for K in ks:
        for e in range(n_eps):
            rng = random.Random(1000 * K + e)
            lang = sorted(by_lang)[e % len(by_lang)]
            cand = by_lang[lang][:]; rng.shuffle(cand)
            scs, qs, vs = [], set(), set()
            for s in cand:
                sq = {f["question"].strip().lower() for f in s["facts"]}; sv = {f["value"].strip().lower() for f in s["facts"]}
                if sq & qs or sv & vs:
                    continue
                scs.append(s); qs |= sq; vs |= sv
                if len(scs) == K:
                    break
            if len(scs) < K:
                continue
            ep = _episode(scs, random.Random(77 + 1000 * K + e), form="direct"); ep["final_gap"] = 0
            fact_sc = {f["value"]: i for i, s in enumerate(scs) for f in s["facts"]}
            told = [(qq, a, v, fact_sc.get(v, -1)) for qq, a, v in ep["qa"] if v in fact_sc]
            rng.shuffle(told)
            told = sorted(told, key=lambda t: t[3])                  # spread over positions
            step = max(1, len(told) // q)
            told = told[::step][:q]
            used = {id(s) for s in scs}
            nv = [s for s in by_lang[lang] if id(s) not in used]
            never = []
            for s in rng.sample(nv, min(len(nv), qn * 3)):
                f = rng.choice(s["facts"])
                if f["question"].strip().lower() not in qs and f["value"].strip().lower() not in vs:
                    never.append((f["question"], f["value"]))
                if len(never) == qn:
                    break
            n_facts = sum(len(s["facts"]) for s in scs)
            msgs = [m for s_ in ep["sessions"] for m in s_["msgs"]]
            out.append({"K": K, "e": e, "lang": lang, "n_facts": n_facts, "n_msgs": len(msgs), "ep": ep,
                        "told": told, "never": never})
    return out
