#!/usr/bin/env python3
"""v2 step 1 — toy capacity test (Mac CPU, no Qwen).  Plan: handoff/V2_PLAN_TH.md step 1.

Question: at an EQUAL state budget, can a deep MLP (Titans/TTT style, gradient inner updates)
store more (key -> value) pairs than the ridge/RLS memory we already have, when keys of different
facts are similar?

The arms separate two different questions, because they fail for different reasons:
  capacity : is the mapping representable and reachable at all?   (offline fit, fixed step budget)
  write    : what a memory gets from a realistic few-step write?  (online one pass, and one pass
             plus replay from a 64-cue buffer, which is the buffer the model already has)
A branch with capacity but no cheap write rule is viable ONLY if the write rule is meta-trained
(TTT / learned init) — that is a budget decision, not a free win.

Arms
  ridge    : G = sum k k^T + lam I ; B = sum v k^T ; read = B G^-1 q      (what the model has now)
  linear   : W (dv x dk), online SGD + momentum + weight decay            (Titans linear)
  mlp2     : 2 hidden layers, GELU, online one-pass inner steps           (Titans deep, no meta-train)
  mlp2rep  : same + replay from a 64-pair buffer on every inner step      (cheap in-model option)
  mlp2off  : offline fit, fixed 8000-step budget                          (capacity upper bound)
  mlp3off  : same with 3 narrower hidden layers                           (depth check)
All arms are matched to the ridge state size (dk=1088, dv=512 -> 1,740,800 params = 6.64 MiB fp32).

Key geometry (--modes):
  indep   : k_i = rho*u + sqrt(1-rho^2) e_i, e_i orthonormalised. The plan as written, but for
            independent keys the ridge solution is EXACT at any rho, so it is only a control.
  lowrank : k_i = rho*u + sqrt(1-rho^2) P z_i, z_i in R^r. Effective rank r+1, the real situation
            (measured key cos .76-.86, collapse after ~10-20 facts). THE GATE USES THIS MODE.

Metrics per N: recall@.8 = fraction with cos(read, gold) >= .80 (a value must be reproduced, not
just ranked first — top-1 alone is gamed by any ordering), mean cos, top-1. C50 = N where
recall@.8 crosses .50 (log2 interpolation between the tested N).

Run:
  python3 "work by deepseek 4.1 flash/v2_toy_capacity.py" \
      --out "work by deepseek 4.1 flash/toy_results.json"
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn

torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
DT = torch.float32
TAU = 0.8            # "the value was actually recalled"
PARAMS_EQ = None     # set from dk,dv in main()


# --------------------------------------------------------------------------- data
def make_data(n, dk, dv, rho, mode, r, seed):
    """(K, V): unit keys (n,dk) with mean pairwise cos ~ rho, unit values (n,dv)."""
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(dk, generator=g)
    u = u / u.norm()
    if mode == "indep":
        e = torch.randn(n, dk, generator=g)
    else:                                        # lowrank: facts in an r-dim subspace + shared u
        P = torch.randn(dk, r, generator=g)
        P, _ = torch.linalg.qr(P)
        e = torch.randn(n, r, generator=g) @ P.T
    e = e - (e @ u).unsqueeze(1) * u             # orthogonal to u
    e = e / e.norm(dim=1, keepdim=True).clamp(min=1e-9)
    k = rho * u + math.sqrt(max(0.0, 1.0 - rho ** 2)) * e
    k = k / k.norm(dim=1, keepdim=True)
    v = torch.randn(n, dv, generator=g)
    v = v / v.norm(dim=1, keepdim=True)
    return k, v


def metrics(out, v):
    out = out / out.norm(dim=1, keepdim=True).clamp(min=1e-9)
    cos = (out * v).sum(-1)
    top1 = ((out @ v.T).argmax(dim=1) == torch.arange(v.shape[0])).float().mean().item()
    return {"recall": (cos >= TAU).float().mean().item(), "cos": cos.mean().item(), "top1": top1}


# --------------------------------------------------------------------------- arms
class Ridge:
    name = "ridge"
    online = True

    def __init__(self, dk, dv, lam=1e-3, **_):
        self.dk, self.dv, self.lam = dk, dv, lam
        self.G = torch.zeros(dk, dk, dtype=DT)
        self.B = torch.zeros(dv, dk, dtype=DT)

    def write(self, k, v):
        self.G += torch.outer(k, k)
        self.B += torch.outer(v, k)

    def finish(self, K, V):
        pass

    def read(self, Q):
        A = self.G + self.lam * torch.eye(self.dk, dtype=DT)
        return (self.B @ torch.linalg.solve(A, Q.T)).T

    def n_params(self):
        return self.dk * self.dk + self.dv * self.dk


class LinearGD:
    """Titans linear memory: W updated online by SGD + momentum + weight decay."""
    name = "linear"
    online = True

    def __init__(self, dk, dv, lr=1e-3, steps=4, wd=1e-4, mom=0.9, **_):
        self.dk, self.dv, self.lr, self.steps = dk, dv, lr, steps
        self.wd, self.mom = wd, mom
        self.W = torch.zeros(dv, dk, dtype=DT)
        self.m = torch.zeros(dv, dk, dtype=DT)

    def write(self, k, v):
        for _ in range(self.steps):
            err = self.W @ k - v
            self.m = self.mom * self.m + torch.outer(err, k)
            self.W -= self.lr * (self.m + self.wd * self.W)

    def finish(self, K, V):
        pass

    def read(self, Q):
        return Q @ self.W.T

    def n_params(self):
        return self.dv * self.dk


def match_width(P, dk, dv, layers):
    a, b = layers - 1, dk + dv
    if a == 0:
        return max(8, int(round(P / b)))
    h = (-b + math.sqrt(b * b + 4 * a * P)) / (2 * a)
    return max(8, int(round(h)))


class MLPMem:
    name = "mlp"
    online = True

    def __init__(self, dk, dv, layers=2, lr=1e-2, steps=8, wd=1e-5, mom=0.9, seed=0,
                 offline=False, budget=3000, batch=64, replay=0, buf_size=64, **_):
        self.dk, self.dv, self.lr, self.steps = dk, dv, lr, steps
        self.offline, self.budget, self.batch = offline, budget, batch
        self.replay, self.buf_size = replay, buf_size
        torch.manual_seed(seed)
        self.h = match_width(PARAMS_EQ, dk, dv, layers)
        dims = [dk] + [self.h] * layers + [dv]
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1], dtype=DT))
            if i < len(dims) - 2:
                mods.append(nn.GELU())
        self.net = nn.Sequential(*mods)
        self.opt = torch.optim.SGD(self.net.parameters(), lr=lr, momentum=mom, weight_decay=wd)
        self.buf = []

    def _step(self, K, V):
        self.opt.zero_grad(set_to_none=True)
        loss = ((self.net(K) - V) ** 2).sum(-1).mean()
        loss.backward()
        self.opt.step()

    def _remember(self, k, v):
        self.buf.append((k, v))
        if len(self.buf) > self.buf_size:
            self.buf.pop(0)

    def write(self, k, v):
        if self.offline:
            self.buf.append((k, v))
            return
        for _ in range(self.steps):
            if self.replay and len(self.buf) > 1:
                j = torch.randint(0, len(self.buf), (self.replay,))
                Kb = torch.stack([self.buf[t][0] for t in j] + [k])
                Vb = torch.stack([self.buf[t][1] for t in j] + [v])
                self._step(Kb, Vb)
            else:
                self._step(k.unsqueeze(0), v.unsqueeze(0))
        self._remember(k, v)

    def finish(self, K, V):
        if not self.offline:
            return
        N = K.shape[0]
        bs = min(N, self.batch)
        for _ in range(min(self.budget, 60 * N)):
            idx = torch.randint(0, N, (bs,))
            self._step(K[idx], V[idx])

    def read(self, Q):
        with torch.no_grad():
            return self.net(Q)

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())


ARMS = {
    "ridge": Ridge,
    "linear": LinearGD,
    "mlp2": lambda **kw: MLPMem(layers=2, offline=False, **kw),
    "mlp2rep": lambda **kw: MLPMem(layers=2, offline=False, replay=8, **kw),
    "mlp2off": lambda **kw: MLPMem(layers=2, offline=True, **kw),
    "mlp3off": lambda **kw: MLPMem(layers=3, offline=True, **kw),
}

GRID = {
    "ridge": [{"lam": x} for x in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)],
    "linear": [{"lr": lr, "steps": s} for lr in (1e-4, 1e-3, 3e-3, 1e-2) for s in (1, 4)],
    "mlp2": [{"lr": lr, "steps": s} for lr in (3e-3, 1e-2, 3e-2, 1e-1) for s in (1, 4, 8)],
    "mlp2rep": [{"lr": lr, "steps": s} for lr in (1e-2, 3e-2, 1e-1) for s in (4, 8)],
    "mlp2off": [{"lr": lr} for lr in (1e-2, 3e-2, 1e-1)],
    "mlp3off": [{"lr": lr} for lr in (1e-2, 3e-2, 1e-1)],
}


def run(arm, spec, K, V, dk, dv, seed):
    m = ARMS[arm](dk=dk, dv=dv, seed=seed, **spec)
    for i in range(K.shape[0]):
        m.write(K[i], V[i])
    m.finish(K, V)
    return metrics(m.read(K), V), m.n_params()


def tune(arms, dk, dv):
    """Pick each arm's hyper-parameters on a DEV seed / N=64 / lowrank rho .8 (never in the sweep)."""
    dev, N = 777, 64
    K, V = make_data(N, dk, dv, 0.8, "lowrank", 16, dev)
    best = {}
    for arm in arms:
        rows = []
        for spec in GRID[arm]:
            t0 = time.time()
            m, _ = run(arm, spec, K, V, dk, dv, dev)
            rows.append((m["recall"], m["cos"], spec, time.time() - t0))
        rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
        best[arm] = rows[0][2]
        print(f"[dev] {arm:8s} {rows[0][2]}  recall@.8 {rows[0][0]:.2f} cos {rows[0][1]:.2f} "
              f"({rows[0][3]:.0f}s)", flush=True)
    return best


def c50(ns, rec):
    for i in range(1, len(ns)):
        if rec[i] < 0.5 <= rec[i - 1]:
            a, b = math.log2(ns[i - 1]), math.log2(ns[i])
            t = (rec[i - 1] - 0.5) / (rec[i - 1] - rec[i])
            return 2 ** (a + t * (b - a))
    return None if rec[-1] >= 0.5 else 0.0


def main():
    global PARAMS_EQ
    ap = argparse.ArgumentParser()
    ap.add_argument("--dk", type=int, default=1088)
    ap.add_argument("--dv", type=int, default=512)
    ap.add_argument("--ns", default="4,16,32,64,128,256")
    ap.add_argument("--rhos", default="0.5,0.8")
    ap.add_argument("--modes", default="lowrank,indep")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--arms", default="ridge,linear,mlp2,mlp2rep,mlp2off,mlp3off")
    ap.add_argument("--out", default="toy_results.json")
    a = ap.parse_args()

    PARAMS_EQ = a.dk * a.dk + a.dv * a.dk
    ns = [int(x) for x in a.ns.split(",")]
    rhos = [float(x) for x in a.rhos.split(",")]
    modes = a.modes.split(",")
    seeds = [int(x) for x in a.seeds.split(",")]
    arms = a.arms.split(",")

    t0 = time.time()
    spec = tune(arms, a.dk, a.dv)
    print()
    rows, n_params = [], {}
    for mode in modes:
        for rho in rhos:
            for arm in arms:
                if mode == "indep" and arm != "ridge":
                    continue                       # control: independent keys are exact for ridge
                sd_list = seeds if mode == "lowrank" else seeds[:1]
                if arm == "mlp3off":
                    sd_list = seeds[:1]            # depth check: one seed is enough
                rec, cos, top1 = [], [], []
                for N in ns:
                    rr, cc, tt = [], [], []
                    for sd in sd_list:
                        K, V = make_data(N, a.dk, a.dv, rho, mode, a.r, 10_000 + sd)
                        m, np_ = run(arm, spec[arm], K, V, a.dk, a.dv, sd)
                        rr.append(m["recall"]); cc.append(m["cos"]); tt.append(m["top1"])
                        n_params[arm] = np_
                    rec.append(sum(rr) / len(rr))
                    cos.append(sum(cc) / len(cc))
                    top1.append(sum(tt) / len(tt))
                c = c50(ns, rec)
                rows.append({"mode": mode, "rho": rho, "arm": arm, "n": ns, "seeds": sd_list,
                             "recall": rec, "cos": cos, "top1": top1, "c50": c})
                print(f"[{mode} rho={rho}] {arm:8s} C50={'-' if c is None else round(c, 1)} "
                      f"recall@.8=" + " ".join(f"{x:.2f}" for x in rec)
                      + f"  ({time.time() - t0:.0f}s)", flush=True)

    # ---------------------------------------------------------------- report
    def fmt(c):
        return ">max" if c is None else ("0" if c == 0 else f"{c:.1f}")

    print("\n| mode | rho | arm | params | MiB | C50 | r@16 | r@64 | r@256 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        idx = {n: i for i, n in enumerate(r["n"])}
        def at(n):
            if n in idx:
                return f"{r['recall'][idx[n]]:.2f}"
            j = min(range(len(r["n"])), key=lambda k: abs(math.log2(r["n"][k]) - math.log2(n)))
            return f"({r['n'][j]}){r['recall'][j]:.2f}"
        print(f"| {r['mode']} | {r['rho']} | {r['arm']} | {n_params[r['arm']]:,} | "
              f"{n_params[r['arm']] * 4 / 2**20:.2f} | {fmt(r['c50'])} | "
              f"{at(16)} | {at(64)} | {at(256)} |")

    # ---------------------------------------------------------------- gate
    def get(arm):
        for r in rows:
            if r["mode"] == "lowrank" and r["rho"] == 0.8 and r["arm"] == arm:
                return r["c50"]
        return None

    base = get("ridge") or 0.0
    cap = max((get(x) or 0.0) for x in ("mlp2off", "mlp3off"))
    wr = max((get(x) or 0.0) for x in ("mlp2", "mlp2rep"))
    cap_pass = cap >= 2 * base if base > 0 else None
    wr_pass = wr >= 2 * base if base > 0 else None
    print(f"\nGATE (lowrank rho=.8):  ridge C50={fmt(base)}   best offline MLP C50={fmt(cap)}   "
          f"best few-step MLP C50={fmt(wr)}")
    print(f"  capacity (representable): "
          f"{'PASS' if cap_pass else 'FAIL' if cap_pass is not None else '?'}"
          f"   cheap write rule: {'PASS' if wr_pass else 'FAIL' if wr_pass is not None else '?'}")
    if cap_pass and not wr_pass:
        print("  -> สาขานี้ viable เฉพาะเมื่อ meta-train write rule (TTT/learned init): "
              "งบขั้น 2 ต้องไปที่การเทรน write rule ไม่ใช่แค่เสียบ MLP เข้าโมเดล")
    elif not cap_pass:
        print("  -> แม้ offline (8000 steps) ก็ไม่ชนะ ridge 2 เท่า: ตัดสาขา MLP ตามกฎหยุด")

    meta = {"dk": a.dk, "dv": a.dv, "r": a.r, "seeds": seeds, "spec": spec, "n_params": n_params,
            "tau": TAU, "offline_budget": 3000,
            "gate": {"ridge_c50": base, "offline_mlp_c50": cap, "fewstep_mlp_c50": wr,
                     "capacity_pass": cap_pass, "write_pass": wr_pass},
            "seconds": round(time.time() - t0, 1)}
    with open(a.out, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)
    print(f"[wrote] {a.out} ({meta['seconds']}s)")


if __name__ == "__main__":
    main()
