#!/usr/bin/env python3
"""Bitwise sibling agreement as a base-free estimator (measurement only, 2026-12-11).

emb_probe found that input-embedding rows bit-identical between two independent releases (Qwen2.5-7B-Instruct,
Qwen2.5-Math-7B) were the base rows in 2356/2356 cases. This asks the element-level version on the heavy-19 children
of Qwen2.5-0.5B: if two or more children hold exactly the same bf16 value at a coordinate, is it the base value?

Estimator "bitmode": per coordinate, the most frequent exact bf16 value among the children if it occurs >= k times,
otherwise the coordinate-wise median. Compared with the plain median on a sample of tensors. The base is read only to score.

  python bitagree_probe.py --base Qwen/Qwen2.5-0.5B --models children_heavy19.txt --out out/bitagree_h19
"""
import argparse
import json

import numpy as np

from emb_probe import load

TENSORS = ["layers.2.self_attn.q_proj.weight", "layers.6.mlp.gate_proj.weight", "layers.12.mlp.down_proj.weight",
           "layers.12.self_attn.v_proj.weight", "layers.18.self_attn.o_proj.weight", "layers.22.mlp.up_proj.weight",
           "layers.12.input_layernorm.weight", "norm.weight"]


def to_bf16_bits(x, dtype):
    if dtype == "BF16":
        return x.astype(np.uint16)
    f = x.astype(np.float32).view(np.uint32)
    return ((f + 0x7FFF + ((f >> 16) & 1)) >> 16).astype(np.uint16)  # round to nearest even


def bits_f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    names = [r.strip() for r in open(a.models) if r.strip()]
    res = {"base": a.base, "children": names, "tensors": {}}
    tot = {}
    for t in TENSORS:
        B, db = load(a.base, t)
        bb = to_bf16_bits(B, db).reshape(-1)
        C = []
        for r in names:
            X, dx = load(r, t)
            if X is None or X.size != B.size:
                print("skip", r, t, flush=True)
                continue
            C.append(to_bf16_bits(X, dx).reshape(-1))
        C = np.stack(C)  # (n, d)
        n, d = C.shape
        Cs = np.sort(C, axis=0)
        # most frequent exact value per column (run lengths in the sorted column)
        best_cnt = np.ones(d, np.int32)
        best_val = Cs[0].copy()
        run = np.ones(d, np.int32)
        for i in range(1, n):
            same = Cs[i] == Cs[i - 1]
            run = np.where(same, run + 1, 1)
            upd = run > best_cnt
            best_cnt = np.where(upd, run, best_cnt)
            best_val = np.where(upd, Cs[i], best_val)
        F = bits_f32(C).astype(np.float64)
        med = np.median(F, axis=0)
        base = bits_f32(bb).astype(np.float64)
        nb = np.linalg.norm(base)
        row = {"n_children": n, "elements": d,
               "child_frac_identical_mean": float((C == bb).mean()),
               "median_err": float(np.linalg.norm(med - base) / nb)}
        for k in (2, 3, 4, 6):
            m = best_cnt >= k
            est = np.where(m, bits_f32(best_val).astype(np.float64), med)
            row[f"k{k}"] = {"coverage": float(m.mean()), "precision": float((best_val[m] == bb[m]).mean()) if m.any() else None,
                            "err": float(np.linalg.norm(est - base) / nb)}
            acc = tot.setdefault(k, np.zeros(3))
            acc += [np.sum((est - base) ** 2), 0, 0]
        acc = tot.setdefault("median", np.zeros(3))
        acc += [np.sum((med - base) ** 2), 0, 0]
        tot.setdefault("nb2", np.zeros(3))[0] += nb ** 2
        res["tensors"][t] = row
        print(t, json.dumps(row), flush=True)
    pooled = {str(k): float(np.sqrt(v[0] / tot["nb2"][0])) for k, v in tot.items() if k != "nb2"}
    res["pooled_err"] = pooled
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    md = [f"# Bitwise sibling agreement: `{a.base}`, {len(names)} children", "",
          "| tensor | children | mean frac. bit-identical to base | median err | k=2 coverage | k=2 precision | k=2 err | k=3 coverage | k=3 precision | k=3 err |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t, r in res["tensors"].items():
        md.append(f"| {t} | {r['n_children']} | {r['child_frac_identical_mean']:.3f} | {100*r['median_err']:.3f}% | "
                  f"{r['k2']['coverage']:.3f} | {r['k2']['precision']:.3f} | {100*r['k2']['err']:.3f}% | "
                  f"{r['k3']['coverage']:.3f} | {r['k3']['precision']:.3f} | {100*r['k3']['err']:.3f}% |")
    md += ["", "pooled error over the sampled tensors: " + ", ".join(f"{k}: {100*v:.3f}%" for k, v in pooled.items())]
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
