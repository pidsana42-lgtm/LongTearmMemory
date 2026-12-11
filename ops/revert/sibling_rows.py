#!/usr/bin/env python3
"""Row-block orthogonal apex (base-free; hidden base read only to score).

Per tensor, rows are split into blocks of B rows; each block gets its own apex weights, solved on
the block's centered Gram (Gram of θ_i − θ̄), which keeps the system well conditioned.
B = 'all' is the per-tensor apex.  Also reports the coordinate-wise median and the oracle
block-hull optimum.  Optionally saves the estimate for one chosen block size.

  python ops/revert/sibling_rows.py --base Qwen/Qwen2.5-0.5B --children children_heavy12.txt \
      --blocks all,4096,256,16,1 --save-block 16 --save-dir out/sibrows_est --out out/sibrows_heavy12
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch
from safetensors.torch import save_file

from sibling_plus import get, handles

dev = "cuda" if torch.cuda.is_available() else "cpu"


def centered(G):  # [..., K, K]
    K = G.shape[-1]
    J = torch.eye(K, dtype=G.dtype, device=G.device) - 1.0 / K
    return J @ G @ J


def apex_batch(G, ridge=1e-9):
    """G [n, K, K] -> w [n, K] (Σw = 1), pairs <θi−c, θj−c> = κ, solved by batched KKT."""
    n, K, _ = G.shape
    Gc = centered(G)
    s = torch.diagonal(Gc, dim1=1, dim2=2).mean(1).clamp_min(1e-30)
    Gc = Gc / s[:, None, None]
    iu = torch.triu_indices(K, K, 1, device=G.device)
    A = torch.cat([Gc[:, iu[0], :] + Gc[:, iu[1], :], -torch.ones(n, iu.shape[1], 1, dtype=G.dtype, device=G.device)], 2)
    y = Gc[:, iu[0], iu[1]]
    M = A.transpose(1, 2) @ A + ridge * torch.eye(K + 1, dtype=G.dtype, device=G.device)
    r = (A.transpose(1, 2) @ y[:, :, None])[:, :, 0]
    KKT = torch.zeros(n, K + 2, K + 2, dtype=G.dtype, device=G.device)
    KKT[:, :K + 1, :K + 1] = M
    KKT[:, :K, K + 1] = 1
    KKT[:, K + 1, :K] = 1
    rhs = torch.cat([r, torch.ones(n, 1, dtype=G.dtype, device=G.device)], 1)
    sol = torch.linalg.solve(KKT, rhs[:, :, None])[:, :K, 0]
    bad = ~torch.isfinite(sol).all(1)
    sol[bad] = 1.0 / K
    return sol / sol.sum(1, keepdim=True)


def hull_batch(G, gb):
    n, K, _ = G.shape
    s = torch.diagonal(G, dim1=1, dim2=2).mean(1).clamp_min(1e-30)
    KKT = torch.zeros(n, K + 1, K + 1, dtype=G.dtype, device=G.device)
    KKT[:, :K, :K] = G / s[:, None, None] + 1e-12 * torch.eye(K, dtype=G.dtype, device=G.device)
    KKT[:, :K, K] = 1
    KKT[:, K, :K] = 1
    rhs = torch.cat([gb / s[:, None], torch.ones(n, 1, dtype=G.dtype, device=G.device)], 1)
    return torch.linalg.solve(KKT, rhs[:, :, None])[:, :K, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="ORACLE, scoring only")
    ap.add_argument("--children", required=True)
    ap.add_argument("--blocks", default="all,4096,256,16,1")
    ap.add_argument("--save-block", default="")
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    repos = [r.strip() for r in open(a.children) if r.strip()]
    hb = handles(a.base)
    keys = sorted(k for k in hb if k != "lm_head.weight")
    H = [handles(r) for r in repos]
    K = len(H)
    blocks = a.blocks.split(",")
    sq = {f"apex B={b}": 0.0 for b in blocks}
    sq.update({f"ORACLE hull B={b}": 0.0 for b in blocks})
    sq["median"] = 0.0
    sq["mean"] = 0.0
    by_tensor = {}
    BB = 0.0
    save = {}
    CH = 4096
    blk = [bs for bs in blocks if bs != "all"]
    assert all(CH % int(bs) == 0 for bs in blk)

    def err(w, G, gb, bbv):  # exact block error from Grams
        return float((torch.einsum("ni,nij,nj->n", w, G, w) - 2 * (w * gb).sum(1) + bbv).sum())

    for n_, k in enumerate(keys):
        shape = tuple(get(hb, k).shape)
        R = shape[0] if len(shape) > 1 else 1
        Gall = torch.zeros(1, K, K, dtype=torch.float64, device=dev)
        gball = torch.zeros(1, K, dtype=torch.float64, device=dev)
        bball = torch.zeros(1, dtype=torch.float64, device=dev)
        rec = {}
        parts = []
        for s0 in range(0, R, CH):
            e0 = min(R, s0 + CH)
            if len(shape) > 1:
                b2 = get(hb, k, s0, e0).to(dev, torch.float32).reshape(e0 - s0, -1)
                X2 = torch.stack([get(h, k, s0, e0).to(dev, torch.float32).reshape(e0 - s0, -1) for h in H])
            else:
                b2 = get(hb, k).to(dev, torch.float32)[None]
                X2 = torch.stack([get(h, k).to(dev, torch.float32)[None] for h in H])
            BB += float((b2.double() ** 2).sum())
            sq["median"] += float(((X2.median(0).values - b2).double() ** 2).sum())
            sq["mean"] += float(((X2.mean(0) - b2).double() ** 2).sum())
            Gall += torch.einsum("irc,jrc->ij", X2.double(), X2.double())[None]
            gball += torch.einsum("irc,rc->i", X2.double(), b2.double())[None]
            bball += (b2.double() ** 2).sum()
            r = e0 - s0
            for bs in blk:
                B = min(r, int(bs))
                nb = (r + B - 1) // B
                pad = nb * B - r
                Xp = torch.nn.functional.pad(X2, (0, 0, 0, pad)) if pad else X2
                bp = torch.nn.functional.pad(b2, (0, 0, 0, pad)) if pad else b2
                Xb = Xp.reshape(K, nb, -1).double()
                bbk = bp.reshape(nb, -1).double()
                G = torch.einsum("inc,jnc->nij", Xb, Xb)
                gb = torch.einsum("inc,nc->ni", Xb, bbk)
                bbv = (bbk ** 2).sum(1)
                w = apex_batch(G)
                wo = hull_batch(G, gb)
                for tag, ww in ((f"apex B={bs}", w), (f"ORACLE hull B={bs}", wo)):
                    e = err(ww, G, gb, bbv)
                    sq[tag] += e
                    rec[tag] = rec.get(tag, 0.0) + e
                if a.save_dir and bs == a.save_block:
                    est = torch.einsum("ni,inc->nc", w.float(), Xb.float()).reshape(-1)[: r * b2.shape[1]]
                    parts.append(est.cpu())
                del Xb, G
        if "all" in blocks:
            w = apex_batch(Gall)
            wo = hull_batch(Gall, gball)
            for tag, ww in (("apex B=all", w), ("ORACLE hull B=all", wo)):
                e = err(ww, Gall, gball, bball)
                sq[tag] += e
                rec[tag] = e
            if a.save_dir and a.save_block == "all":
                parts = [sum(float(w[0, i]) * get(H[i], k).float() for i in range(K)).reshape(-1)]
        if a.save_dir:
            save[k] = torch.cat(parts).reshape(shape).to(torch.bfloat16).contiguous()
        by_tensor[k] = rec
        if (n_ + 1) % 40 == 0:
            print(f"  [{n_+1}/{len(keys)}]", {t: f"{100*math.sqrt(v/BB):.3f}%" for t, v in sq.items()}, flush=True)
    rel = {t: math.sqrt(v / BB) for t, v in sq.items()}
    json.dump({"children": repos, "rel": rel, "by_tensor": by_tensor}, open(a.out + ".json", "w"))
    if a.save_dir:
        os.makedirs(a.save_dir, exist_ok=True)
        save_file(save, os.path.join(a.save_dir, "model.safetensors"))
    L = [f"# Row-block orthogonal apex, K = {K}", "", "| estimator | rel. error | reads base? |", "|---|---:|---|"]
    for t, v in rel.items():
        L.append(f"| {t} | {100*v:.3f}% | {'yes (ceiling)' if t.startswith('ORACLE') else 'no'} |")
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
