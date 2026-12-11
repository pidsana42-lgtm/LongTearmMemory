#!/usr/bin/env python3
"""Explore per-tensor orthogonal-apex variants from cached per-tensor Grams (no weights needed).

For c_t = Σ_i w_{t,i} θ_i^t with Σ w = 1, the oracle error is exact from the Grams:
    ‖c_t − b_t‖² = wᵀ G_t w − 2 wᵀ g_t + β_t
so any per-tensor weighting can be scored instantly.  Estimators read only G_t (children);
g_t, β_t (base) are used for scoring only.

  python ops/revert/apex_lab.py out/grams_heavy12.json
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict

import numpy as np

d = json.load(open(sys.argv[1]))
keys = d["keys"]
G = {k: np.array(d["G"][k]) for k in keys}
g = {k: np.array(d["gb"][k]) for k in keys}
bb = d["bb"]
K = len(d["names"])
BB = sum(bb.values())
size = {k: int(np.prod(d["shapes"][k])) for k in keys}


def err2(k, w):
    return float(w @ G[k] @ w - 2 * w @ g[k] + bb[k])


def rel(W):  # W: dict key -> w
    return math.sqrt(sum(err2(k, W[k]) for k in keys) / BB)


def system(Gm):
    """Rows of the pair system A [w; q] = y (q = ‖c‖²) and the scale s."""
    iu = np.triu_indices(K, 1)
    A = np.zeros((len(iu[0]), K + 1))
    A[:, :K] = Gm[iu[0]] + Gm[iu[1]]
    A[:, K] = -1.0
    y = Gm[iu]
    return A, y, float(np.diag(Gm).mean())


def apex(Gm, prior=None, rho=0.0, pair_w=None, rcond=None):
    """min ‖A[w;q] − y‖² + rho·s²‖w − prior‖², Σw = 1 as a heavy row.  Translation-invariant, so
    it is solved on the centered Gram (Gram of θ_i − θ̄), which is far better conditioned."""
    Gc = centered(Gm)
    A, y, s = system(Gc)
    if pair_w is not None:
        A, y = A * pair_w[:, None], y * pair_w
    s = max(s, 1e-30)
    rowsA, rowsy = [A / s], [y / s]
    if prior is not None and rho > 0:
        R = np.zeros((K, K + 1))
        R[:, :K] = np.sqrt(rho) * np.eye(K)
        rowsA.append(R)
        rowsy.append(np.sqrt(rho) * prior)
    c = np.zeros((1, K + 1))
    c[0, :K] = 1e3
    rowsA.append(c)
    rowsy.append(np.array([1e3]))
    sol = np.linalg.lstsq(np.vstack(rowsA), np.concatenate(rowsy), rcond=rcond)[0]
    w = sol[:K]
    return w / w.sum()


def oracle_hull(Gm, gm):
    KKT = np.zeros((K + 1, K + 1))
    KKT[:K, :K] = Gm
    KKT[:K, K] = 1
    KKT[K, :K] = 1
    return np.linalg.lstsq(KKT, np.concatenate([gm, [1.0]]), rcond=None)[0][:K]


def centered(Gm):
    """Gram of the children relative to their mean: removes the huge common ‖θ‖² part."""
    J = np.eye(K) - 1.0 / K
    return J @ Gm @ J


def group_of(k, how):
    m = re.match(r"layers\.(\d+)\.(.*)", k)
    if not m:
        return ("other", k) if how != "all" else "all"
    L, rest = int(m.group(1)), m.group(2)
    kind = re.sub(r"\.(weight|bias)$", "", rest)
    if how == "all":
        return "all"
    if how == "type":
        return kind
    if how == "layer":
        return L
    if how == "layer_type":
        return (L, kind)
    if how == "band4":
        return (L // 4, kind)
    raise ValueError(how)


def grouped(how, **kw):
    groups = defaultdict(list)
    for k in keys:
        groups[group_of(k, how)].append(k)
    W = {}
    for _, ks in groups.items():
        Gm = sum(G[k] for k in ks)
        w = apex(Gm, **kw)
        for k in ks:
            W[k] = w
    return W, groups


rows = []
uni = {k: np.ones(K) / K for k in keys}
rows.append(("mean", rel(uni)))
Wg, _ = grouped("all")
wg = Wg[keys[0]]
rows.append(("apex global", rel(Wg)))
for how in ("type", "band4", "layer", "layer_type"):
    W, gr = grouped(how)
    rows.append((f"apex grouped by {how} ({len(gr)} groups)", rel(W)))
    W, gr = grouped(how, prior=wg, rho=0.1)
    rows.append((f"apex grouped by {how}, ridge→global ρ=0.1", rel(W)))
rows.append(("apex per tensor", rel({k: apex(G[k]) for k in keys})))
# hierarchical: per tensor shrunk toward its type-group solution
Wt, _ = grouped("type", prior=wg, rho=0.1)
for rho in (0.01, 0.1, 1.0):
    rows.append((f"per tensor, ridge→type-group ρ={rho:g}", rel({k: apex(G[k], prior=Wt[k], rho=rho) for k in keys})))
# oracle ceilings
rows.append(("ORACLE hull, one w", rel({k: oracle_hull(sum(G.values()), sum(g.values())) for k in keys})))
for how in ("type", "band4", "layer", "layer_type"):
    groups = defaultdict(list)
    for k in keys:
        groups[group_of(k, how)].append(k)
    W = {}
    for ks in groups.values():
        w = oracle_hull(sum(G[k] for k in ks), sum(g[k] for k in ks))
        for k in ks:
            W[k] = w
    rows.append((f"ORACLE hull grouped by {how}", rel(W)))
rows.append(("ORACLE hull per tensor", rel({k: oracle_hull(G[k], g[k]) for k in keys})))

for name, v in rows:
    print(f"{name:55s} {100*v:7.3f}%")
# where does the per-tensor oracle gain come from?
share = sorted(((bb[k] and err2(k, wg) - err2(k, oracle_hull(G[k], g[k]))), k) for k in keys)[::-1][:12]
print("\nlargest per-tensor oracle gains over global apex (share of ‖b‖² error):")
tot = sum(err2(k, wg) for k in keys)
for v, k in share:
    print(f"  {k:45s} {100*v/tot:6.2f}%  size {size[k]}")
