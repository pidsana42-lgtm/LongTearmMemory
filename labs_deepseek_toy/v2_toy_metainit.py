#!/usr/bin/env python3
"""v2 step 1A — can a LEARNED INIT make a deep MLP writable in a few steps?

Step 1 showed: at equal state, an MLP off the shelf has 3.75x the capacity of ridge
(C50 90.5 vs 24.1) but a realistic few-step write stores NOTHING (C50 0). The failure is the
write rule, not the capacity. Titans/TTT answer to this is meta-training the initialization so a
handful of inner steps already memorizes.

This script meta-trains theta0 with Reptile on the same task distribution (lowrank keys,
rho .8, r=16, N drawn from 16/32/64, one sequential pass, `steps` inner SGD steps per fact),
then evaluates the SAME few-step write rule at N = 4..256 against the ridge C50 from step 1.

PASS (step-2 sub-gate) : with <= 8 steps/fact, C50 >= 2x ridge C50 (>= 48.3).
Also reports the step budget curve (4/8/32/128) so the real model knows what it must pay.

Run: python3 "work by deepseek 4.1 flash/v2_toy_metainit.py"
"""
import copy
import json
import os
import random
import time

import torch

import v2_toy_capacity as tc
from v2_toy_capacity import MLPMem, c50, make_data, metrics

torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
DK, DV, R, RHO = 1088, 512, 16, 0.8
RIDGE_C50 = 24.1          # measured in step 1 (same geometry, 2 seeds)


def inner_write(net, opt, K, V, steps):
    """One sequential pass; `steps` SGD steps per fact (the write rule we want to make cheap)."""
    N = K.shape[0]
    for i in range(N):
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = ((net(K[i:i + 1]) - V[i:i + 1]) ** 2).sum(-1).mean()
            loss.backward()
            opt.step()


def reptile(iters, steps, lr, beta, seed, log_every=50):
    torch.manual_seed(seed)
    base = MLPMem(DK, DV, layers=2, lr=lr, steps=steps, seed=seed)
    theta = copy.deepcopy(base.net.state_dict())
    rng = random.Random(1234 + seed)
    t0 = time.time()
    for it in range(1, iters + 1):
        N = rng.choice([16, 32, 64])
        K, V = make_data(N, DK, DV, RHO, "lowrank", R, 500_000 + seed * 10_000 + it)
        net = MLPMem(DK, DV, layers=2, lr=lr, steps=steps, seed=seed)
        net.net.load_state_dict(theta)
        opt = torch.optim.SGD(net.net.parameters(), lr=lr, momentum=0.9, weight_decay=1e-5)
        inner_write(net.net, opt, K, V, steps)
        if beta >= 1.0:
            theta = copy.deepcopy(net.net.state_dict())
        else:
            with torch.no_grad():
                for k, p in net.net.state_dict().items():
                    theta[k] = theta[k] + beta * (p - theta[k])
        if it % log_every == 0:
            r = eval_init(theta, steps, lr, [64], [0])[0]
            print(f"[reptile {it}/{iters}] dev N=64 recall@.8 {r:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    return theta


def eval_init(theta, steps, lr, ns, seeds):
    out = []
    for N in ns:
        vals = []
        for sd in seeds:
            K, V = make_data(N, DK, DV, RHO, "lowrank", R, 10_000 + sd)
            m = MLPMem(DK, DV, layers=2, lr=lr, steps=steps, seed=sd)
            m.net.load_state_dict(theta)
            inner_write(m.net, m.opt, K, V, steps)
            vals.append(metrics(m.read(K), V)["recall"])
        out.append(sum(vals) / len(vals))
    return out


def main():
    tc.PARAMS_EQ = DK * DK + DV * DK   # module-global read by MLPMem.__init__
    t_all = time.time()
    res = {"ridge_c50": RIDGE_C50, "runs": []}

    for lr in (1e-1, 3e-2):
        theta = reptile(iters=300, steps=8, lr=lr, beta=0.5, seed=0)
        ns = [4, 16, 32, 64, 128, 256]
        rec = eval_init(theta, 8, lr, ns, [0, 1, 2])
        c = c50(ns, rec)
        print(f"[eval lr={lr} steps=8] C50={'-' if c is None else round(c, 1)} "
              + " ".join(f"{x:.2f}" for x in rec), flush=True)
        res["runs"].append({"lr": lr, "steps": 8, "c50": c, "recall": rec, "n": ns})

        if lr == 1e-1:      # step-budget curve for the best lr candidate
            for st in (4, 32, 128):
                r2 = eval_init(theta, st, lr, ns, [0, 1])
                c2 = c50(ns, r2)
                print(f"[eval lr={lr} steps={st}] C50={'-' if c2 is None else round(c2, 1)} "
                      + " ".join(f"{x:.2f}" for x in r2), flush=True)
                res["runs"].append({"lr": lr, "steps": st, "c50": c2, "recall": r2, "n": ns})
            torch.save(theta, "metainit_lr0.1.pt")

    # ---- verdict
    best = max((r["c50"] or 0.0) for r in res["runs"] if r["steps"] <= 8)
    ok = best >= 2 * RIDGE_C50
    print(f"\nGATE: ridge C50={RIDGE_C50}  best learned-init C50 (<=8 steps)={best:.1f}  "
          f"-> {'PASS' if ok else 'FAIL'}")
    if ok:
        print("  -> เขียนได้ถูกในเชิงหลักการ: ขั้น 2 มีเหตุผล แต่ต้อง pre-train init บน episode distribution ก่อน")
    else:
        print("  -> แม้แต่ learned init ก็ยังไม่พอใน 8 steps: ตัดสาขา MLP ตามกฎหยุด แล้วไปทาง read path")
    res["gate"] = {"best_c50_8steps": best, "pass": ok}
    res["seconds"] = round(time.time() - t_all, 1)
    json.dump(res, open("metainit_results.json", "w"), indent=1)
    print(f"[wrote] metainit_results.json ({res['seconds']}s)")


if __name__ == "__main__":
    main()
