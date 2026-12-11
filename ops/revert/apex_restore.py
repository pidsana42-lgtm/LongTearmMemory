#!/usr/bin/env python3
"""Orthogonal-apex estimate of a hidden base from its children (Gram matrix only).

Observation (sibling_restore.py): children of one base branch off at nearly
right angles, cos(Δ_i, Δ_j) ≈ 0.  If v_i = θ_i − b are mutually orthogonal and
b = c + h with c in the affine hull of the children and h ⟂ hull, then

    ⟨θ_i − c, θ_j − c⟩ = −‖h‖²        for every pair i ≠ j.

With c = Σ w_i θ_i (Σ w = 1) and G the Gram matrix of the children this is
LINEAR in (w, t'):   (Gw)_i + (Gw)_j + t' = G_ij,   t' = −‖h‖² − wᵀGw.
Least squares over all pairs gives

    c      the foot of the perpendicular from b onto the children's hull
           (the best estimate inside the hull — no base needed)
    ‖h‖    the predicted remaining distance c → b (no base needed)

The base is read only to score: ‖c − b‖ and the true ‖h‖ come from the
(K+1)×(K+1) Gram matrix with b appended.

  python ops/revert/apex_restore.py --base Qwen/Qwen2.5-0.5B --children kids.txt \
      --out ops/revert/out/apex_qwen25
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open


def handles(repo: str) -> dict:
    d = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"], local_files_only=True)
    h = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors"):
            fh = safe_open(os.path.join(d, f), framework="pt")
            for k in fh.keys():
                h[k[len("model."):] if k.startswith("model.") else k] = (fh, k)
    return h


def shape(h, k):
    fh, raw = h[k]
    return tuple(fh.get_slice(raw).get_shape())


def solve(G: torch.Tensor):
    """Least-squares (w, t') for the pairwise orthogonality equations."""
    K = G.shape[0]
    rows, rhs = [], []
    for i in range(K):
        for j in range(i + 1, K):
            r = torch.zeros(K + 1, dtype=torch.float64)
            r[:K] = G[i] + G[j]
            r[K] = 1.0
            rows.append(r)
            rhs.append(G[i, j])
    A = torch.stack(rows)
    y = torch.stack(rhs)
    # Σw = 1 as a heavily weighted row (scale-matched to the Gram entries)
    s = float(G.diag().mean())
    cons = torch.zeros(K + 1, dtype=torch.float64)
    cons[:K] = s
    A = torch.cat([A, cons[None] * 10])
    y = torch.cat([y, torch.tensor([s * 10], dtype=torch.float64)])
    sol = torch.linalg.lstsq(A, y[:, None]).solution[:, 0]
    w, tp = sol[:K], float(sol[K])
    w = w / w.sum()
    h2 = -(tp + float(w @ G @ w))
    resid = float(((A @ torch.cat([w, torch.tensor([tp], dtype=torch.float64)]) - y) ** 2).mean() ** 0.5)
    return w, h2, resid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="ORACLE, scoring only")
    ap.add_argument("--children", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repos = [r.strip() for r in open(args.children) if r.strip()]
    hb = handles(args.base)
    keys = sorted(k for k in hb if k != "lm_head.weight")
    H, names = [], []
    for r in repos:
        try:
            h = handles(r)
        except Exception as e:
            print(f"skip {r}: {type(e).__name__}")
            continue
        if all(k in h and shape(h, k) == shape(hb, k) for k in keys):
            H.append(h)
            names.append(r)
        else:
            print(f"skip {r}: key/shape mismatch")
    K = len(H)
    print(f"{K} children", flush=True)

    # Gram of [children..., base] in float64, one pass over the weights
    Gf = torch.zeros(K + 1, K + 1, dtype=torch.float64)
    for n, k in enumerate(keys):
        X = torch.stack([h[k][0].get_tensor(h[k][1]).double().reshape(-1) for h in H] +
                        [hb[k][0].get_tensor(hb[k][1]).double().reshape(-1)])
        if not torch.isfinite(X).all():
            raise SystemExit(f"non-finite weights in {k}")
        Gf += X @ X.T
        if (n + 1) % 60 == 0:
            print(f"  [{n+1}/{len(keys)}]", flush=True)
    G = Gf[:K, :K]
    gb = Gf[:K, K]
    bb = float(Gf[K, K])
    nb = math.sqrt(bb)

    def err(w):  # ‖Σ w_i θ_i − b‖ / ‖b‖ from the Gram only
        return math.sqrt(max(float(w @ G @ w) - 2 * float(w @ gb) + bb, 0.0)) / nb

    ones = torch.ones(K, dtype=torch.float64) / K
    w, h2, resid = solve(G)
    # oracle best point in the hull: min ‖Σ w θ − b‖ s.t. Σw = 1  (scoring ceiling)
    KKT = torch.zeros(K + 1, K + 1, dtype=torch.float64)
    KKT[:K, :K] = G
    KKT[:K, K] = 1
    KKT[K, :K] = 1
    rhs = torch.cat([gb, torch.tensor([1.0], dtype=torch.float64)])
    w_or = torch.linalg.solve(KKT, rhs)[:K]

    # observed pairwise cos of Δ (oracle) for the record
    D = G - gb[:, None] - gb[None, :] + bb
    dn = D.diag().sqrt()
    C = D / (dn[:, None] * dn[None, :])
    off = C[~torch.eye(K, dtype=torch.bool)]

    res = {
        "children": names, "K": K,
        "identity_each": {n: math.sqrt(float(D[i, i])) / nb for i, n in enumerate(names)},
        "mean_rel": err(ones),
        "apex_rel": err(w), "apex_weights": dict(zip(names, map(float, w))),
        "predicted_h_rel": math.sqrt(max(h2, 0.0)) / nb if h2 > 0 else float("nan"),
        "h2_raw": h2, "lsq_resid": resid,
        "oracle_hull_rel": err(w_or),
        "pairwise_cos_mean": float(off.mean()), "pairwise_cos_std": float(off.std()),
    }
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    best = min(res["identity_each"].values())
    L = [f"# Orthogonal-apex estimate (`{args.base}` hidden, {K} children)", "",
         f"- pairwise cos(Δ_i, Δ_j) (oracle): mean **{res['pairwise_cos_mean']:.4f}** ± {res['pairwise_cos_std']:.4f}",
         "", "| estimate | rel. error to base | uses base? |", "|---|---:|---|",
         f"| best single child | {100*best:.2f}% | to pick it, yes |",
         f"| mean of children | {100*res['mean_rel']:.2f}% | no |",
         f"| **orthogonal apex foot c** | **{100*res['apex_rel']:.2f}%** | **no** |",
         f"| oracle best point in hull | {100*res['oracle_hull_rel']:.2f}% | yes (ceiling) |", "",
         f"- predicted remaining distance ‖h‖/‖b‖ (no base): **{100*res['predicted_h_rel']:.2f}%** "
         f"vs true ‖c − b‖/‖b‖ {100*res['apex_rel']:.2f}%"]
    open(args.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
