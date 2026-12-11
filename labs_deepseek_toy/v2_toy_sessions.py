#!/usr/bin/env python3
"""v2 step 1A' — the write rule the model actually uses: consolidate a SESSION at a time.

Step 1 and 1A showed the problem is not step count but ORDER: writing facts one at a time
(one pass, even 128 steps/fact) never memorizes, while fitting random minibatches over the same
facts does. The model does not write one fact at a time — consolidate() replays the 64-cue
episodic buffer at the end of a session, so all cues of a session are available together.

This measures that setting: N facts arrive in sessions of S facts; at the end of each session the
MLP takes `epochs` passes over that session's cues (shuffled minibatches) and nothing else.
Read after all sessions. Reports per-session (age) retention, which is the forgetting curve the
sequel needs, not just the final average.

Arms: ridge (one pass, exact) vs mlp-session (rehearsal within the session only).
Equal state: 1,740,800 params / 6.64 MiB fp32 (dk=1088, dv=512).

Run: python3 "work by deepseek 4.1 flash/v2_toy_sessions.py"
"""
import json
import math
import os
import time

import torch

import v2_toy_capacity as tc
from v2_toy_capacity import MLPMem, Ridge, make_data, metrics

torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
DK, DV, R, RHO = 1088, 512, 16, 0.8
SESSION, PASSES = 8, 4          # 8 cues per session (buffer 64 >> 8), 4 shuffled passes over them


def session_write(m, K, V, sess, passes):
    """Consolidate one session: shuffled minibatches over that session's cues only."""
    n = K.shape[0]
    for _ in range(passes):
        perm = torch.randperm(n)
        for i in range(0, n, sess):
            idx = perm[i:i + sess]
            m._step(K[idx], V[idx])


def run(arm, N, sess, passes, seed):
    K, V = make_data(N, DK, DV, RHO, "lowrank", R, 10_000 + seed)
    if arm == "ridge":
        m = Ridge(DK, DV, lam=1e-3)
        for i in range(N):
            m.write(K[i], V[i])
    else:
        m = MLPMem(DK, DV, layers=2, lr=1e-1, steps=1, seed=seed)
        for i in range(0, N, sess):
            session_write(m, K[i:i + sess], V[i:i + sess], sess, passes)
    out = m.read(K)
    out = out / out.norm(dim=1, keepdim=True).clamp(min=1e-9)
    cos = (out * V).sum(-1)
    rec = (cos >= 0.8).float()
    # retention by age: the first session is the oldest
    ages = torch.arange(N) // sess
    by_age = [rec[ages == a].mean().item() for a in range(int(ages.max().item()) + 1)]
    return {"recall": rec.mean().item(), "cos": cos.mean().item(), "by_age": by_age}


def c50(ns, rec):
    for i in range(1, len(ns)):
        if rec[i] < 0.5 <= rec[i - 1]:
            a, b = math.log2(ns[i - 1]), math.log2(ns[i])
            t = (rec[i - 1] - 0.5) / (rec[i - 1] - rec[i])
            return 2 ** (a + t * (b - a))
    return None if rec[-1] >= 0.5 else 0.0


def main():
    tc.PARAMS_EQ = DK * DK + DV * DK
    t0 = time.time()
    ns = [16, 32, 64, 128, 256]
    res = {"session": SESSION, "passes": PASSES, "rows": []}
    for arm in ("ridge", "mlp_session"):
        recs = []
        for N in ns:
            vals = [run(arm, N, SESSION, PASSES, sd) for sd in (0, 1)]
            r = sum(v["recall"] for v in vals) / len(vals)
            c = sum(v["cos"] for v in vals) / len(vals)
            recs.append(r)
            res["rows"].append({"arm": arm, "N": N, "recall": r, "cos": c,
                                "by_age": vals[0]["by_age"]})
            print(f"[{arm:11s}] N={N:3d} recall@.8={r:.2f} cos={c:.2f} "
                  f"by_age={['%.2f' % x for x in vals[0]['by_age']]}  ({time.time() - t0:.0f}s)",
                  flush=True)
        c = c50(ns, recs)
        res["rows"].append({"arm": arm, "c50": c})
        print(f"[{arm:11s}] C50={'-' if c is None else round(c, 1)}\n", flush=True)

    g = {r["arm"]: r["c50"] for r in res["rows"] if "c50" in r}
    ok = (g.get("mlp_session") or 0) >= 2 * (g.get("ridge") or 0)
    print(f"GATE: ridge C50={g.get('ridge')}  mlp-session C50={g.get('mlp_session')}  "
          f"-> {'PASS' if ok else 'FAIL'}")
    res["gate"] = {"ridge": g.get("ridge"), "mlp": g.get("mlp_session"), "pass": ok}
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open("session_results.json", "w"), indent=1)
    print(f"[wrote] session_results.json ({res['seconds']}s)")


if __name__ == "__main__":
    main()
