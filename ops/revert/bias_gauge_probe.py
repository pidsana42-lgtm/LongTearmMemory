#!/usr/bin/env python3
"""Two cheap weight-space checks (2026-12-13), base read only to score, HTTP range reads only.

(1) Attention-bias survival: fraction of q/k/v_proj.bias entries bit-identical to the base, per layer, vs the
    weights of the same layer. Qwen2.5 (7B, 1.5B) and the MiMo-7B trunk.
(2) SwiGLU gauge imbalance as a base-free map of where Delta went: for each MLP neuron i of the post-trained
    model, delta_i = |log(||up_i|| / ||down_:,i||)| (up/down rescaling leaves the function unchanged). Score:
    Spearman correlation between delta_i(post) and the per-neuron relative change vs base; and whether the base
    itself is balanced (median delta_i, base vs post).

  python bias_gauge_probe.py --out bias_gauge
"""
import argparse
import json

import numpy as np

from emb_probe import f32
from mtp_probe import index, read

BIAS_PAIRS = [("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct", 28), ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", 28),
              ("XiaomiMiMo/MiMo-7B-Base", "XiaomiMiMo/MiMo-7B-SFT", 36)]
GAUGE_PAIRS = [("Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-1.7B", [0, 7, 14, 21, 27]),
               ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", [0, 7, 14, 21, 27])]


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"bias": [], "gauge": []}
    for base, post, nl in BIAS_PAIRS:
        ib, ip = index(base), index(post)
        for layer in sorted({0, nl // 4, nl // 2, 3 * nl // 4, nl - 1}):
            for t in ("q_proj.bias", "k_proj.bias", "v_proj.bias", "q_proj.weight"):
                k = f"model.layers.{layer}.self_attn.{t}"
                if k not in ib or k not in ip:
                    continue
                rb, rp = read(base, ib[k]), read(post, ip[k])
                xb, xp = f32(*rb).astype(np.float64).ravel(), f32(*rp).astype(np.float64).ravel()
                row = {"pair": post, "layer": layer, "tensor": t, "ident": float((rb[0] == rp[0]).mean()),
                       "rel": float(np.linalg.norm(xp - xb) / (np.linalg.norm(xb) + 1e-30))}
                res["bias"].append(row)
                print(f"bias {post:28s} L{layer:2d} {t:14s} ident {row['ident']:.1%} rel {row['rel']:.3%}", flush=True)
        json.dump(res, open(a.out + ".json", "w"), indent=1)
    for base, post, layers in GAUGE_PAIRS:
        ib, ip = index(base), index(post)
        for layer in layers:
            W = {}
            for who, repo, ix in (("b", base, ib), ("p", post, ip)):
                for t in ("up_proj", "down_proj"):
                    k = f"model.layers.{layer}.mlp.{t}.weight"
                    W[who + t] = f32(*read(repo, ix[k])).astype(np.float32)
            def delta(w):
                return np.abs(np.log(np.linalg.norm(W[w + "up_proj"], axis=1) / np.linalg.norm(W[w + "down_proj"], axis=0)))
            db, dp = delta("b"), delta("p")
            chg = (np.linalg.norm(W["pup_proj"] - W["bup_proj"], axis=1) / np.linalg.norm(W["bup_proj"], axis=1)
                   + np.linalg.norm(W["pdown_proj"] - W["bdown_proj"], axis=0) / np.linalg.norm(W["bdown_proj"], axis=0))
            row = {"pair": post, "layer": layer, "median_delta_base": float(np.median(db)),
                   "median_delta_post": float(np.median(dp)), "spearman_delta_post_vs_change": spearman(dp, chg),
                   "spearman_abs_ddelta_vs_change": spearman(np.abs(dp - db), chg),
                   "top10pct_overlap": float(len(set(np.argsort(-dp)[:len(dp) // 10]) & set(np.argsort(-chg)[:len(dp) // 10])) / (len(dp) // 10))}
            res["gauge"].append(row)
            print(f"gauge {post:28s} L{layer:2d} med delta base {row['median_delta_base']:.3f} post {row['median_delta_post']:.3f} | "
                  f"rho(delta_post, change) {row['spearman_delta_post_vs_change']:+.3f} | top10% overlap {row['top10pct_overlap']:.2f} (chance 0.10)", flush=True)
            del W
        json.dump(res, open(a.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
