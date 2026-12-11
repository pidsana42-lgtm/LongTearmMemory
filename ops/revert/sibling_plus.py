#!/usr/bin/env python3
"""Better base-free consensus of public fine-tunes (hidden base read only to score).

Estimators over the children θ_1..θ_K of a hidden base b:
  mean, median, trimmed mean (10%, 20%), geometric median (Weiszfeld, per tensor),
  orthogonal apex with ONE weight vector (global Gram) and PER TENSOR (own Gram),
  weighted median with the global apex weights (clipped ≥ 0),
  and two oracle ceilings: best point of the global / per-tensor affine hull.
Tensors are processed in row chunks, so 26 children of a 0.5B model fit in memory.
The error is ‖θ̂ − b‖/‖b‖ over all shared tensors (lm_head excluded, tied).

  python ops/revert/sibling_plus.py --base Qwen/Qwen2.5-0.5B --children children_heavy12.txt \
      --save-dir out/sibplus_est --out out/sibplus_heavy12
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

sys_dev = "cuda" if torch.cuda.is_available() else "cpu"
CHUNK = 60_000_000  # elements per child per chunk


def handles(repo):
    d = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])
    h = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors") and not f.startswith("._"):
            fh = safe_open(os.path.join(d, f), framework="pt")
            for k in fh.keys():
                h[k[len("model."):] if k.startswith("model.") else k] = (fh, k)
    return h


def get(h, k, s=None, e=None):
    fh, raw = h[k]
    if s is None:
        return fh.get_tensor(raw)
    return fh.get_slice(raw)[s:e]


def apex_solve(G, w0=None, rho=0.0):
    K = G.shape[0]
    rows, rhs = [], []
    for i in range(K):
        for j in range(i + 1, K):
            r = torch.zeros(K + 1, dtype=torch.float64)
            r[:K] = G[i] + G[j]
            r[K] = 1.0
            rows.append(r)
            rhs.append(G[i, j])
    A, y = torch.stack(rows), torch.stack(rhs)
    s = float(G.diag().mean())
    cons = torch.zeros(K + 1, dtype=torch.float64)
    cons[:K] = s
    A = torch.cat([A, cons[None] * 10])
    y = torch.cat([y, torch.tensor([s * 10], dtype=torch.float64)])
    if w0 is not None and rho > 0:  # ridge toward the global apex weights
        R = torch.zeros(K, K + 1, dtype=torch.float64)
        R[:, :K] = torch.eye(K, dtype=torch.float64) * s * rho
        A = torch.cat([A, R])
        y = torch.cat([y, w0.double() * s * rho])
    sol = torch.linalg.lstsq(A, y[:, None]).solution[:, 0]
    w = sol[:K]
    return w / w.sum()


def hull_oracle(G, gb):
    K = G.shape[0]
    KKT = torch.zeros(K + 1, K + 1, dtype=torch.float64)
    KKT[:K, :K] = G
    KKT[:K, K] = 1
    KKT[K, :K] = 1
    rhs = torch.cat([gb, torch.tensor([1.0], dtype=torch.float64)])
    return torch.linalg.lstsq(KKT, rhs[:, None]).solution[:K, 0]


def wmedian(X, w):  # X [K, n], w [K] ≥ 0, Σw = 1
    v, idx = torch.sort(X, 0)
    cw = torch.cumsum(w[idx], 0)
    pos = (cw < 0.5).sum(0, keepdim=True).clamp(max=X.shape[0] - 1)
    return v.gather(0, pos)[0]


def geomed(X, iters=30, eps=1e-8):
    z = X.median(0).values
    for _ in range(iters):
        d = (X - z).norm(dim=1).clamp_min(eps)
        w = 1.0 / d
        z = (w[:, None] * X).sum(0) / w.sum()
    return z


def shorth(X, frac=0.5):
    """Mean of the shortest window holding ceil(frac*K) sorted values (half-sample mode)."""
    K = X.shape[0]
    h = max(2, math.ceil(frac * K))
    v, _ = torch.sort(X, 0)
    width = v[h - 1:] - v[:K - h + 1]
    i = width.argmin(0, keepdim=True)
    idx = i + torch.arange(h, device=X.device)[:, None]
    return v.gather(0, idx).mean(0)


def trim(X, frac):
    K = X.shape[0]
    t = int(math.floor(K * frac))
    if t == 0:
        return X.mean(0)
    v, _ = torch.sort(X, 0)
    return v[t:K - t].mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="ORACLE, scoring only")
    ap.add_argument("--children", required=True)
    ap.add_argument("--save-dir", default="", help="write median and best base-free estimates here")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-grams", action="store_true", help="write per-tensor Grams (children + base) to OUT.json and stop")
    a = ap.parse_args()
    repos = [r.strip() for r in open(a.children) if r.strip()]
    hb = handles(a.base)
    keys = sorted(k for k in hb if k != "lm_head.weight")
    H, names = [], []
    for r in repos:
        try:
            h = handles(r)
        except Exception as e:  # noqa: BLE001
            print("skip", r, type(e).__name__, flush=True)
            continue
        if all(k in h and tuple(h[k][0].get_slice(h[k][1]).get_shape()) ==
               tuple(hb[k][0].get_slice(hb[k][1]).get_shape()) for k in keys):
            H.append(h)
            names.append(r)
        else:
            print("skip", r, "key/shape mismatch", flush=True)
    K = len(H)
    print(K, "children", flush=True)

    def chunks(k):
        t = get(hb, k)
        n = t.numel()
        rows = t.shape[0] if t.dim() > 1 else n
        per = max(1, (n // rows))
        step = max(1, CHUNK // max(1, per * K))
        for s in range(0, rows, step):
            e = min(rows, s + step)
            Xs = torch.stack([get(h, k, s, e).float().reshape(-1) for h in H]).to(sys_dev)
            yield s, e, Xs, t[s:e].float().reshape(-1).to(sys_dev)

    # pass 1: per-tensor Grams (children + base), global Gram
    Gt, gbt, bbt = {}, {}, {}
    for n_, k in enumerate(keys):
        G = torch.zeros(K, K, dtype=torch.float64)
        gb = torch.zeros(K, dtype=torch.float64)
        bb = 0.0
        for _, _, X, y in chunks(k):
            Xd = X.double()
            G += (Xd @ Xd.T).cpu()
            gb += (Xd @ y.double()).cpu()
            bb += float((y.double() ** 2).sum())
        Gt[k], gbt[k], bbt[k] = G, gb, bb
        if (n_ + 1) % 60 == 0:
            print(f"  gram [{n_+1}/{len(keys)}]", flush=True)
    if a.dump_grams:
        shapes = {k: list(get(hb, k).shape) for k in keys}
        json.dump({"names": names, "keys": keys, "shapes": shapes, "G": {k: v.tolist() for k, v in Gt.items()},
                   "gb": {k: v.tolist() for k, v in gbt.items()}, "bb": bbt}, open(a.out + ".json", "w"))
        print("dumped", a.dump_grams, flush=True)
        return
    Gg = sum(Gt.values())
    gbg = sum(gbt.values())
    BB = sum(bbt.values())
    w_glob = apex_solve(Gg)
    w_or = hull_oracle(Gg, gbg)
    w_pos = w_glob.clamp_min(0)
    w_pos = w_pos / w_pos.sum()
    print("global apex w:", [round(float(x), 3) for x in w_glob], flush=True)

    RHOS = [0.1, 1.0, 10.0]
    ests = ["mean", "median", "shorth50", "shorth33", "trim10", "trim20", "geomed", "apex_global", "apex_tensor",
            *[f"apex_tensor_ridge{r:g}" for r in RHOS],
            "wmedian_apex", "oracle_hull_global", "oracle_hull_tensor"]
    sq = {e: 0.0 for e in ests}
    save = {e: {} for e in ("median", "shorth50", "shorth33")} if a.save_dir else None
    for n_, k in enumerate(keys):
        wt = apex_solve(Gt[k]) if K > 2 else w_glob
        wto = hull_oracle(Gt[k], gbt[k])
        wr = {r: apex_solve(Gt[k], w_glob, r) for r in RHOS}
        parts = {e: [] for e in (save or {})}
        for s, e_, X, y in chunks(k):
            E = {
                "mean": X.mean(0), "median": X.median(0).values, "shorth50": shorth(X, 0.5), "shorth33": shorth(X, 1 / 3), "trim10": trim(X, 0.10), "trim20": trim(X, 0.20),
                "geomed": geomed(X),
                "apex_global": (w_glob.to(X.device, X.dtype)[:, None] * X).sum(0),
                "apex_tensor": (wt.to(X.device, X.dtype)[:, None] * X).sum(0),
                **{f"apex_tensor_ridge{r:g}": (wr[r].to(X.device, X.dtype)[:, None] * X).sum(0) for r in RHOS},
                "wmedian_apex": wmedian(X, w_pos.to(X.device, X.dtype)),
                "oracle_hull_global": (w_or.to(X.device, X.dtype)[:, None] * X).sum(0),
                "oracle_hull_tensor": (wto.to(X.device, X.dtype)[:, None] * X).sum(0),
            }
            for e, v in E.items():
                sq[e] += float(((v - y).double() ** 2).sum())
            for e in parts:
                parts[e].append(E[e].cpu())
        if save is not None:
            shp = tuple(get(hb, k).shape)
            for e in parts:
                save[e][k] = torch.cat(parts[e]).reshape(shp).to(torch.bfloat16).contiguous()
        if (n_ + 1) % 60 == 0:
            print(f"  est [{n_+1}/{len(keys)}]", flush=True)
    rel = {e: math.sqrt(v / BB) for e, v in sq.items()}
    D = Gg - gbg[:, None] - gbg[None, :] + BB
    single = {nm: math.sqrt(float(D[i, i]) / BB) for i, nm in enumerate(names)}
    res = {"children": names, "K": K, "rel": rel, "single": single,
           "w_apex_global": [float(x) for x in w_glob], "w_oracle_hull": [float(x) for x in w_or]}
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    if save is not None:
        for e, sd in save.items():
            os.makedirs(os.path.join(a.save_dir, e), exist_ok=True)
            save_file(sd, os.path.join(a.save_dir, e, "model.safetensors"))
    L = [f"# Better sibling consensus (`{a.base}` hidden), K = {K}", "",
         f"best single child {100*min(single.values()):.2f}%", "",
         "| estimator | rel. error to base | reads base? |", "|---|---:|---|"]
    for e in ests:
        L.append(f"| {e} | {100*rel[e]:.3f}% | {'yes (ceiling)' if e.startswith('oracle') else 'no'} |")
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
