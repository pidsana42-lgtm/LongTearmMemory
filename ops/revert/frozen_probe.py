#!/usr/bin/env python3
"""Generic frozen-module check (2026-12-13): which tensors of a post-trained release are bit-identical to its
pretrained parent? Used for the vision tower / multimodal projector of Gemma-3 (pt vs it). The parent is read only
to score. Reads tensors by HTTP range requests; no model is loaded.

  python frozen_probe.py --a unsloth/gemma-3-4b-pt --b unsloth/gemma-3-4b-it --out frozen_gemma3_4b
"""
import argparse
import gc
import json
import re

import numpy as np

from emb_probe import f32
from mtp_probe import index, read


def group(k):
    if "multi_modal_projector" in k:
        return "projector"
    if "vision" in k:
        return "vision_tower"
    if "embed_tokens" in k:
        return "embed"
    return "language_trunk"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--trunk_every", type=int, default=6, help="sample every n-th language layer to save bandwidth")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ia, ib = index(a.a), index(a.b)
    keys = []
    for k in sorted(set(ia) & set(ib)):
        g = group(k)
        m = re.search(r"language_model.*layers\.(\d+)\.", k)
        if g == "language_trunk" and m and int(m.group(1)) % a.trunk_every:
            continue
        keys.append(k)
    print(len(keys), "tensors to compare", flush=True)
    rows = []
    for k in keys:
        ra, rb = read(a.a, ia[k]), read(a.b, ib[k])
        n_el = ra[0].size
        gc.collect()
        fa, fb = ra[0].ravel(), rb[0].ravel()
        na = nd = same = 0.0
        for s in range(0, fa.size, 1 << 24):  # chunked: embed_tokens is 670M params
            ca = f32(fa[s:s + (1 << 24)], ra[1]).astype(np.float64)
            cb = f32(fb[s:s + (1 << 24)], rb[1]).astype(np.float64)
            na += float(ca @ ca)
            nd += float((cb - ca) @ (cb - ca))
            same += float((fa[s:s + (1 << 24)] == fb[s:s + (1 << 24)]).sum())
        del ra, rb, fa, fb
        rows.append({"tensor": k, "group": group(k), "numel": int(n_el),
                     "rel": float(np.sqrt(nd) / (np.sqrt(na) + 1e-30)), "ident": same / n_el})
        r = rows[-1]
        print(f"{r['group']:15s} {k[:70]:70s} rel {r['rel']:.4%} ident {r['ident']:.1%}", flush=True)
    summ = {}
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g]
        w = np.array([r["numel"] for r in rs], float)
        summ[g] = {"tensors": len(rs), "params": int(w.sum()),
                   "rel": float(np.average([r["rel"] for r in rs], weights=w)),
                   "ident": float(np.average([r["ident"] for r in rs], weights=w)),
                   "fully_identical_tensors": sum(r["ident"] == 1.0 for r in rs)}
    json.dump({"a": a.a, "b": a.b, "rows": rows, "summary": summ}, open(a.out + ".json", "w"), indent=1)
    md = [f"# Frozen-module check: `{a.b}` vs parent `{a.a}` (parent read only to score)", "",
          "| group | tensors | params | rel ‖Δ‖/‖W‖ | bit-identical | fully identical tensors |",
          "|---|---:|---:|---:|---:|---:|"]
    for g, s in summ.items():
        md.append(f"| {g} | {s['tensors']} | {s['params']:,} | {s['rel']:.4%} | {s['ident']:.2%} | "
                  f"{s['fully_identical_tensors']} / {s['tensors']} |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
