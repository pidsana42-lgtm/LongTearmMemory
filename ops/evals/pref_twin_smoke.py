"""Data-only smoke test for PREF_TWIN twin construction (no model). Mirrors pref_twin_loss's message filtering."""
import random, sys, os
sys.path.insert(0, os.getcwd())
from multifact import load_multifact, _episode
data = load_multifact("dataset/multifact_train_nearmiss.jsonl")
rng = random.Random(0); ok = skip = 0; ex = None
for i in range(400):
    ep = _episode([rng.choice(data)], random.Random(i))
    qa = [it for it in ep["qa"] if len(it) > 2 and it[2]]
    q, a, v = rng.choice(qa); vl = v.lower()
    sess = [dict(s_, msgs=[m for m in s_["msgs"] if vl not in m.lower()]) for s_ in ep["sessions"]]
    others = [o for _, _, o in qa if o and o.lower() != vl and vl not in o.lower() and o.lower() not in vl]
    good = sum(len(s_["msgs"]) for s_ in sess) > 0 and all(vl not in m.lower() for s_ in sess for m in s_["msgs"])
    if good:
        ok += 1
        rej = a.replace(v, rng.choice(others)) if (others and v in a) else a
        if ex is None or i == 7:
            ex = (ep["sessions"][0]["msgs"], sess[0]["msgs"], q, a, rej)
    else:
        skip += 1
print(f"never-twin built {ok}/{ok+skip}")
full, red, q, a, rej = ex
print("FULL :", full); print("NEVER:", red); print("Q    :", q); print("told  chosen:", a); print("never rejected:", rej)
