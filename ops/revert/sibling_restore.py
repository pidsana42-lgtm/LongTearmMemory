#!/usr/bin/env python3
"""Recover a hidden base from many full fine-tunes of it (no base, no adapters).

Setting.  Only children θ_i = θ_base + Δ_i are public, each a *full-parameter*
fine-tune by a different party.  θ_base itself is never read by the estimator;
it is loaded only to score the estimate (simulation on a pair whose base is
public, e.g. Qwen2.5-0.5B).

Pipeline
  1. base-free lineage gate on a tensor sample
       - coordinate-wise median M of all children
       - drop children far from M (continued-pretrain / unrelated runs)
       - collapse near-duplicate chains (a fine-tune of another child is a
         grandchild: it carries its parent's Δ twice) -> keep the one nearer M
  2. estimators over the kept set, every tensor, chunked:
       mean, coordinate-wise median, 20% trimmed mean
     and random subsets of size N to get error-vs-N curves
  3. oracle diagnostics (scoring only): per-child ‖Δ_i‖/‖θ‖, pairwise
     cos(Δ_i, Δ_j), and the shared fraction ‖mean Δ‖² / mean ‖Δ_i‖² — the
     part averaging can never remove
  4. writes the best estimate as safetensors for a behaviour probe

Usage
  HF_HUB_CACHE=/Volumes/Seagate/ltm_revert/hf_cache python ops/revert/sibling_restore.py \
      --base Qwen/Qwen2.5-0.5B --children pick.txt --out ops/revert/out/sibling_qwen25
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

CHUNK = 2048  # rows per chunk


def local(repo: str) -> str:
    return snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"],
                             local_files_only=True)


class Ckpt:
    def __init__(self, repo: str):
        self.repo = repo
        d = local(repo)
        self.h = {}
        for f in sorted(os.listdir(d)):
            if f.endswith(".safetensors"):
                fh = safe_open(os.path.join(d, f), framework="pt")
                for k in fh.keys():
                    self.h[norm_key(k)] = (fh, k)

    def has(self, k: str) -> bool:
        return k in self.h

    def get(self, k: str, rows: slice | None = None) -> torch.Tensor:
        fh, raw = self.h[k]
        if rows is None:
            return fh.get_tensor(raw).float()
        return fh.get_slice(raw)[rows].float()

    def shape(self, k: str) -> list[int]:
        fh, raw = self.h[k]
        return fh.get_slice(raw).get_shape()


def norm_key(k: str) -> str:
    return k[len("model."):] if k.startswith("model.") else k


def sample_keys(keys: list[str]) -> list[str]:
    want = []
    for L in (0, 6, 12, 18, 23):
        for t in ("self_attn.q_proj.weight", "self_attn.o_proj.weight",
                  "mlp.down_proj.weight", "mlp.gate_proj.weight"):
            k = f"layers.{L}.{t}"
            if k in keys:
                want.append(k)
    return want


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="ORACLE: used only to score")
    ap.add_argument("--children", required=True, help="file with one repo per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--far", type=float, default=8.0,
                    help="drop child if dist-to-median > far x median dist")
    ap.add_argument("--dup", type=float, default=0.5,
                    help="pair is one chain if d_ij < dup x min(d_iM, d_jM): the two "
                         "are closer to each other than either is to the consensus "
                         "(copies, or a child and its own fine-tune)")
    ap.add_argument("--leak", type=float, default=1e-4,
                    help="ORACLE, reporting only: rel distance to base below which a "
                         "child counts as a re-saved copy of the base")
    ap.add_argument("--sizes", default="1,2,4,8,16")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--save", default="", help="dir to write the estimate (all kept, leak-free)")
    ap.add_argument("--save-est", default="median", choices=("mean", "median", "trim20"))
    args = ap.parse_args()
    t0 = time.time()

    repos = [r.strip() for r in open(args.children) if r.strip() and not r.startswith("#")]
    base = Ckpt(args.base)
    keys = sorted(k for k in base.h if k != "lm_head.weight")
    kids = []
    for r in repos:
        try:
            c = Ckpt(r)
        except Exception as e:  # not downloaded / broken
            print(f"skip {r}: {type(e).__name__}")
            continue
        bad = [k for k in keys if not c.has(k) or c.shape(k) != base.shape(k)]
        if bad:
            print(f"skip {r}: {len(bad)} keys missing/mismatched (e.g. {bad[0]})")
            continue
        kids.append(c)
    names = [c.repo for c in kids]
    K = len(kids)
    print(f"{K} usable children")

    # ---------------------------------------------------------- 1. base-free gate
    sk = sample_keys(keys)
    W = [torch.cat([c.get(k).reshape(-1) for k in sk]) for c in kids]
    Wb = torch.cat([base.get(k).reshape(-1) for k in sk])           # oracle (scoring)
    M = torch.stack(W).median(0).values
    nM = float(M.norm())
    d_med = [float((w - M).norm()) / nM for w in W]
    pair = {(i, j): float((W[i] - W[j]).norm()) / nM for i, j in itertools.combinations(range(K), 2)}
    med_d = sorted(d_med)[K // 2]
    med_pair = sorted(pair.values())[len(pair) // 2]
    keep = [i for i in range(K) if d_med[i] <= args.far * med_d]
    dropped = {names[i]: f"far ({d_med[i]:.3f} > {args.far}x{med_d:.3f})" for i in range(K) if i not in keep}
    for (i, j), d in sorted(pair.items(), key=lambda x: x[1]):
        if i in keep and j in keep and d < args.dup * min(d_med[i], d_med[j]):
            loser = i if d_med[i] > d_med[j] else j
            keep.remove(loser)
            dropped[names[loser]] = f"chain with {names[j if loser == i else i]} (d={d:.3f})"
    print(f"gate keeps {len(keep)}/{K}")
    for n, why in dropped.items():
        print(f"  drop {n}: {why}")

    # oracle diagnostics on the sample
    D = [w - Wb for w in W]
    rel_child = [float(d.norm() / Wb.norm()) for d in D]
    cos = {}
    leaks = [i for i in keep if rel_child[i] < args.leak]
    keep_nl = [i for i in keep if i not in leaks]
    print(f"oracle: {len(leaks)} kept children are copies of the base: {[names[i] for i in leaks]}")
    for i, j in itertools.combinations(keep_nl, 2):
        cos[f"{i},{j}"] = float(D[i] @ D[j] / (D[i].norm() * D[j].norm()))
    Dk = torch.stack([D[i] for i in keep_nl])
    shared = float(Dk.mean(0).norm() ** 2 / (Dk.norm(dim=1) ** 2).mean())
    del W, D, Dk, M

    # ---------------------------------------------------------- 2. estimators
    rng = random.Random(0)
    sizes = [n for n in (int(x) for x in args.sizes.split(",")) if n <= len(keep)]
    # main curve excludes re-saved copies of the base (they are a leak, not a
    # recovery); "all+leak" shows what the raw gate output would give
    subsets = [("all", tuple(keep_nl)), ("all+leak", tuple(keep))]
    sizes = [n for n in sizes if n <= len(keep_nl)]
    for n in sizes:
        for s in range(args.seeds if n < len(keep_nl) else 1):
            subsets.append((f"N{n}s{s}", tuple(sorted(rng.sample(keep_nl, n)))))
    ests = ("mean", "median", "trim20")
    err2 = {(tag, e): 0.0 for tag, _ in subsets for e in ests}
    ident2 = [0.0] * K
    base2 = 0.0
    save = {}

    for ki, k in enumerate(keys):
        shp = base.shape(k)
        rows = shp[0]
        out_rows = []
        for r0 in range(0, rows, CHUNK):
            sl = slice(r0, min(rows, r0 + CHUNK))
            b = base.get(k, sl)
            X = torch.stack([kids[i].get(k, sl) for i in range(K)])
            base2 += float((b.double() ** 2).sum())
            for i in range(K):
                ident2[i] += float(((X[i] - b).double() ** 2).sum())
            for tag, idx in subsets:
                S = X[list(idx)]
                for e in ests:
                    if e == "mean":
                        est = S.mean(0)
                    elif e == "median":
                        est = S.median(0).values if len(idx) > 2 else S.mean(0)
                    else:
                        m = len(idx)
                        cut = int(0.2 * m)
                        est = (S.sort(0).values[cut:m - cut].mean(0)
                               if m - 2 * cut >= 1 and cut > 0 else S.mean(0))
                    err2[(tag, e)] += float(((est - b).double() ** 2).sum())
                    if tag == "all" and e == args.save_est and args.save:  # leak-free
                        out_rows.append(est.to(torch.bfloat16))
        if out_rows:
            save[k] = torch.cat(out_rows).reshape(shp).contiguous()
        if (ki + 1) % 40 == 0:
            print(f"  [{ki+1}/{len(keys)}] {k}", flush=True)

    rel = {f"{t}|{e}": math.sqrt(v / base2) for (t, e), v in err2.items()}
    ident = {names[i]: math.sqrt(ident2[i] / base2) for i in range(K)}
    best_ident = min(ident[names[i]] for i in keep_nl)
    curve = {}
    for n in sizes + ["all", "all+leak"]:
        for e in ests:
            vals = [rel[f"{t}|{e}"] for t, _ in subsets
                    if (t == n if isinstance(n, str) else t.startswith(f"N{n}s"))]
            if vals:
                curve[f"{n}|{e}"] = sum(vals) / len(vals)

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        save_file(save, os.path.join(args.save, "model.safetensors"))

    res = {"base_oracle": args.base, "children": names, "kept": [names[i] for i in keep], "leaks": [names[i] for i in leaks],
           "dropped": dropped, "dist_to_median": dict(zip(names, d_med)),
           "rel_child_vs_base_sample": dict(zip(names, rel_child)),
           "identity_rel_full": ident, "best_single_child_rel": best_ident,
           "pairwise_cos_delta_kept": cos,
           "shared_fraction": shared, "curve": curve, "subsets": subsets,
           "elapsed_s": time.time() - t0}
    json.dump(res, open(args.out + ".json", "w"), indent=1)

    L = [f"# Hidden-base recovery from sibling fine-tunes (`{args.base}` hidden)", "",
         f"- children usable: **{K}**, kept by the base-free gate: **{len(keep)}** "
         f"(of which **{len(leaks)}** are re-saved copies of the base -> excluded from the curve)",
         f"- best single kept child (identity baseline): **{100*best_ident:.2f}%** rel. error; "
         f"official Instruct alone: **{100*ident.get('Qwen/Qwen2.5-0.5B-Instruct', float('nan')):.2f}%**",
         f"- shared fraction of Δ (oracle, sample): **{100*shared:.1f}%** — the floor averaging cannot remove",
         f"- mean pairwise cos(Δ_i, Δ_j) among kept: **{sum(cos.values())/max(1,len(cos)):.3f}**", "",
         "## Error vs number of siblings (‖θ̂ − θ_base‖/‖θ_base‖, all tensors)", "",
         "| N | mean | median | trimmed 20% |", "|---|---:|---:|---:|"]
    for n in sizes + ["all", "all+leak"]:
        lab = {"all": f"all ({len(keep_nl)})", "all+leak": f"all + copies ({len(keep)})"}.get(n, n)
        L.append(f"| {lab} | " + " | ".join(
            f"{100*curve.get(f'{n}|{e}', float('nan')):.2f}%" for e in ests) + " |")
    L += ["", "## Children", "", "| child | ‖θ_i−θ_base‖/‖θ_base‖ (oracle) | dist to median | gate |",
          "|---|---:|---:|---|"]
    for i, n in enumerate(names):
        L.append(f"| `{n}` | {100*ident[n]:.2f}% | {d_med[i]:.3f} | "
                 f"{('copy of base (leak)' if i in leaks else 'keep') if i in keep else dropped.get(n, '')} |")
    L.append(f"\n_elapsed {time.time()-t0:.0f}s_\n")
    open(args.out + ".md", "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
