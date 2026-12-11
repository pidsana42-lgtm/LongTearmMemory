#!/usr/bin/env python3
"""Head-to-head root finding: MoTHer (Horwitz et al., ICLR 2025) vs the right-angle test.

MoTHer, following its released code (MoTHer_FullFT.py, MDST.py, utils.py):
  * distance  = mean over attention weight tensors of the RMS difference,
  * kurtosis  = Σ over attention-output tensors of the excess kurtosis of the weights,
  * edge cost = dist + λ·mean(dist)·[ku_child > ku_parent] (λ = 0.3; 'rev' flips the sign test),
  * tree      = minimum-weight arborescence (Edmonds); root = the node with no parent.
  Adaptation: the released code keeps square matrices only (ViT); Qwen3 and DeepSeek-V3
  attention matrices are rectangular, so all 2-D attention tensors are used.
Right-angle test: as in official_pick.py, on Frobenius distances over all shared layer tensors.

Two settings per model set: base HIDDEN (pick the release nearest the base, scored by the
oracle distance) and base INCLUDED as a candidate (is the base itself chosen as the root?).

  python ops/revert/mother_compare.py --base Qwen/Qwen2.5-0.5B --models children_heavy12.txt --out out/mother_q25h12
"""
from __future__ import annotations

import argparse
import itertools
import json
import math

import networkx as nx
import torch

from official_pick import SKIP, handles, shape

LAM = 0.3


def kurt(x):
    x = x.double().reshape(-1)
    x = x - x.mean()
    m2 = (x * x).mean()
    return float((x ** 4).mean() / (m2 * m2) - 3.0)


def mother_root(names, dist, ku, rev=False):
    n = len(names)
    mean = sum(dist[i][j] for i in range(n) for j in range(n) if i != j) / max(1, n * (n - 1))
    G = nx.DiGraph()
    for i in range(n):  # i = parent, j = child
        for j in range(n):
            if i == j:
                continue
            bad = (ku[j] > ku[i]) if not rev else (ku[j] < ku[i])
            G.add_edge(i, j, weight=dist[i][j] + LAM * mean * float(bad))
    T = nx.minimum_spanning_arborescence(G, attr="weight")  # Edmonds' algorithm, as in MoTHer
    has_parent = {v for _, v in T.edges()}
    roots = [i for i in range(n) if i not in has_parent]
    return roots[0], [(names[u], names[v]) for u, v in T.edges()]


def right_angle(D, idx):
    best, sc_all = None, {}
    for c in idx:
        oth = [i for i in idx if i != c]
        sc = []
        for i, j in itertools.combinations(oth, 2):
            a_, b_, d_ = D[c][i], D[c][j], D[i][j]
            if a_ > 0 and b_ > 0:
                cs = (a_ * a_ + b_ * b_ - d_ * d_) / (2 * a_ * b_)
                sc.append(min(abs(cs), abs(1 - cs)))
        sc_all[c] = max(sc) if sc else float("nan")
    best = min(sc_all, key=lambda c: sc_all[c])
    return best, sc_all


def right_angle_v2(D, idx):
    """Chain-aware variant: a pair counts as 'same chain' only if it is truly collinear with c
    (c→i→j: D_ci + D_ij ≈ D_cj), not merely at a small angle as seen from a distant outlier."""
    sc_all = {}
    for c in idx:
        oth = [i for i in idx if i != c]
        sc = []
        for i, j in itertools.combinations(oth, 2):
            a_, b_, d_ = D[c][i], D[c][j], D[i][j]
            if a_ > 0 and b_ > 0 and d_ > 0:
                cs = (a_ * a_ + b_ * b_ - d_ * d_) / (2 * a_ * b_)
                col = min(a_ + d_ - b_, b_ + d_ - a_) / d_  # 0 when c, nearer, farther are on a line
                sc.append(min(abs(cs), col))
        sc_all[c] = max(sc) if sc else float("nan")
    return min(sc_all, key=lambda c: sc_all[c]), sc_all


def core(D, idx):
    """Non-peripheral candidates: median distance to the others <= median pairwise distance."""
    import statistics as st
    med_all = st.median(D[i][j] for i in idx for j in idx if i < j)
    return [c for c in idx if st.median(D[c][j] for j in idx if j != c) <= med_all]


def right_angle_combined(D, idx):
    """Pre-registered held-out rule: collinear-chain score (v2), candidates restricted to the core."""
    _, sc = right_angle_v2(D, idx)
    C = core(D, idx)
    return min(C, key=lambda c: sc[c]), sc


def right_angle_core(D, idx):
    _, sc = right_angle(D, idx)
    C = core(D, idx)
    return min(C, key=lambda c: sc[c]), sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    names = [r.strip() for r in open(a.models) if r.strip()]
    hb = handles(a.base)
    bkeys = sorted(k for k in hb if not any(s in k for s in SKIP))
    H, used = [], []
    for r in names:
        try:
            h = handles(r)
        except Exception as e:  # noqa: BLE001
            print("skip", r, type(e).__name__, flush=True)
            continue
        if sum(k in h and shape(h, k) == shape(hb, k) for k in bkeys) / len(bkeys) < 0.8:
            print("skip", r, "coverage", flush=True)
            continue
        H.append(h)
        used.append(r)
    allh = H + [hb]
    alln = used + ["<BASE>"]
    N = len(allh)
    keys = [k for k in bkeys if all(k in h and shape(h, k) == shape(hb, k) for h in allh)]
    att = [k for k in keys if ("self_attn" in k or ".attention." in k) and k.endswith("weight") and len(shape(hb, k)) == 2]
    kuk = [k for k in att if "o_proj" in k or "output" in k]
    print(f"{len(used)} models, {len(keys)} common tensors, {len(att)} attention, {len(kuk)} for kurtosis", flush=True)
    G = torch.zeros(N, N, dtype=torch.float64)
    rms_sum = torch.zeros(N, N, dtype=torch.float64)
    ku = [0.0] * N
    for n_, k in enumerate(keys):
        X = torch.stack([h[k][0].get_tensor(h[k][1]).double().reshape(-1) for h in allh])
        Gk = X @ X.T
        G += Gk
        if k in att:
            sq = Gk.diag()
            rms_sum += ((sq[:, None] + sq[None] - 2 * Gk).clamp_min(0) / X.shape[1]).sqrt()
        if k in kuk:
            for i in range(N):
                ku[i] += kurt(X[i])
        if (n_ + 1) % 200 == 0:
            print(f"  [{n_+1}/{len(keys)}]", flush=True)
    sq = G.diag()
    D = (sq[:, None] + sq[None] - 2 * G).clamp_min(0).sqrt().tolist()
    Dm = (rms_sum / max(1, len(att))).tolist()
    nb = math.sqrt(float(sq[N - 1]))
    orel = [D[i][N - 1] / nb for i in range(N)]
    res = {"models": used, "names": alln, "oracle_rel": dict(zip(alln, orel)), "kurtosis": dict(zip(alln, ku)),
           "D_frob": D, "D_mother": Dm}
    L = [f"# MoTHer vs right-angle test (`{a.base}`)", "",
         f"{len(used)} releases; {len(keys)} shared tensors; MoTHer: {len(att)} attention tensors, kurtosis on {len(kuk)}", "",
         "| setting | method | root picked | its distance to base (oracle) | base picked? |", "|---|---|---|---:|---|"]
    best_child = min(range(N - 1), key=lambda i: orel[i])
    for setting, idx in (("base hidden", list(range(N - 1))), ("base included", list(range(N)))):
        sub_n = [alln[i] for i in idx]
        sub_D = [[Dm[i][j] for j in idx] for i in idx]
        sub_k = [ku[i] for i in idx]
        picks = {}
        for rev in (False, True):
            r, edges = mother_root(sub_n, sub_D, sub_k, rev)
            picks[f"MoTHer{' (rev)' if rev else ''}"] = idx[r]
            res[f"{setting}|MoTHer{'_rev' if rev else ''}|edges"] = edges
        picks["kurtosis min"] = min(idx, key=lambda i: ku[i])
        picks["kurtosis max"] = max(idx, key=lambda i: ku[i])
        ra, sc = right_angle(D, idx)
        picks["right-angle (ours)"] = ra
        ra2, sc2 = right_angle_v2(D, idx)
        picks["right-angle v2, collinear chains (ours)"] = ra2
        res[f"{setting}|right_angle_v2_scores"] = {alln[c]: v for c, v in sc2.items()}
        picks["right-angle core (ours)"] = right_angle_core(D, idx)[0]
        picks["right-angle combined, PRE-REGISTERED (ours)"] = right_angle_combined(D, idx)[0]
        res[f"{setting}|right_angle_scores"] = {alln[c]: v for c, v in sc.items()}
        if setting == "base hidden":
            picks["ORACLE best release"] = best_child
        for m, p in picks.items():
            res[f"{setting}|{m}"] = alln[p]
            L.append(f"| {setting} | {m} | `{alln[p].split('/')[-1]}` | {100*orel[p]:.2f}% | "
                     f"{'yes' if p == N - 1 else ('no' if setting == 'base included' else '—')} |")
        if setting == "base included":
            ed = res["base included|MoTHer|edges"]
            from_base = sum(1 for u, v in ed if u == "<BASE>")
            L.append(f"| base included | MoTHer tree | {from_base}/{len(ed)} edges leave the base | | |")
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
