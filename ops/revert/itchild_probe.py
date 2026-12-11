#!/usr/bin/env python3
"""Do fine-tunes of the *instruct* model carry information about the base?

Children of θ_it are θ_j = θ_it + δ_j.  Averaging them converges to θ_it, so
they can help only if some δ_j point back toward the base (δ_j · (−Δ) > 0,
with Δ = θ_it − θ_base), e.g. abliterated / uncensored / raw-text runs.

Per child (oracle, scoring only): ‖θ_j−θ_base‖/‖θ_base‖, cos(δ_j, −Δ), and the
best possible single-direction step  θ_it + α* δ_j  (α* = ⟨δ_j,−Δ⟩/‖δ_j‖²).
Base-free estimators: mean of the children, and θ_it + α·mean(δ) on an α grid
(the grid optimum is an oracle upper bound for any extrapolation rule).

  python ops/revert/itchild_probe.py --base Qwen/Qwen2.5-0.5B \
      --it Qwen/Qwen2.5-0.5B-Instruct --discover 25 --out out/itchild_qwen25
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open

ALPHAS = (-1.0, 0.5, 1, 2, 4, 8, 16)


def handles(repo: str) -> dict:
    d = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])
    h = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors"):
            fh = safe_open(os.path.join(d, f), framework="pt")
            for k in fh.keys():
                h[k[len("model."):] if k.startswith("model.") else k] = (fh, k)
    return h


def get(h, k):
    fh, raw = h[k]
    return fh.get_tensor(raw).double()


def discover(it: str, n: int, base: str) -> list[str]:
    api = HfApi()
    ref = api.model_info(it, files_metadata=True)
    size = sum(s.size or 0 for s in ref.siblings if s.rfilename.endswith(".safetensors"))
    bad = set()
    for r in (it, base):
        i = api.model_info(r, files_metadata=True)
        bad |= {s.lfs.sha256 for s in i.siblings if s.lfs}
    out, seen = [], set()
    for m in api.list_models(filter=f"base_model:finetune:{it}", sort="downloads", limit=600):
        try:
            i = api.model_info(m.id, files_metadata=True)
        except Exception:
            continue
        names = [s.rfilename for s in i.siblings]
        st = [s for s in i.siblings if s.rfilename.endswith(".safetensors")]
        if not st or any("adapter" in x for x in names):
            continue
        sz = sum(s.size or 0 for s in st)
        if not (abs(sz - size) < 0.01 * size or abs(sz - 2 * size) < 0.02 * size):
            continue
        sh = frozenset(s.lfs.sha256 for s in st if s.lfs)
        if sh & bad or sh in seen:
            continue
        seen.add(sh)
        out.append(m.id)
        if len(out) >= n:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="ORACLE, scoring only")
    ap.add_argument("--it", required=True)
    ap.add_argument("--children", default="", help="comma list; added to --discover")
    ap.add_argument("--discover", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    kids = [c for c in args.children.split(",") if c]
    if args.discover:
        kids += [k for k in discover(args.it, args.discover, args.base) if k not in kids]
    hb, hi = handles(args.base), handles(args.it)
    keys = sorted(k for k in hb if k != "lm_head.weight" and k in hi)
    H = {}
    for k in kids:
        try:
            h = handles(k)
        except Exception as e:
            print(f"skip {k}: {type(e).__name__}")
            continue
        if not all(torch.isfinite(get(h, kk)).all() for kk in keys[:3] + keys[-3:]):
            print(f"skip {k}: non-finite weights")
            continue
        if all(kk in h and h[kk][0].get_slice(h[kk][1]).get_shape() ==
               hb[kk][0].get_slice(hb[kk][1]).get_shape() for kk in keys):
            H[k] = h
        else:
            print(f"skip {k}: shape/key mismatch")
    names = list(H)
    K = len(names)
    print(f"{K} usable children of {args.it}")

    b2 = d2 = 0.0
    dd = {n: 0.0 for n in names}           # ‖δ_j‖²
    dneg = {n: 0.0 for n in names}         # ⟨δ_j, −Δ⟩
    e2 = {n: 0.0 for n in names}           # ‖θ_j − θ_b‖²
    m2 = mneg = 0.0                        # ‖mean δ‖², ⟨mean δ, −Δ⟩
    for k in keys:
        b, it = get(hb, k), get(hi, k)
        D = it - b
        b2 += float((b * b).sum())
        d2 += float((D * D).sum())
        acc = torch.zeros_like(b)
        for n in names:
            x = get(H[n], k)
            dj = x - it
            dd[n] += float((dj * dj).sum())
            dneg[n] += float((dj * -D).sum())
            e2[n] += float(((x - b) ** 2).sum())
            acc += dj
        if K:
            md = acc / K
            m2 += float((md * md).sum())
            mneg += float((md * -D).sum())

    rows = []
    for n in names:
        cos = dneg[n] / math.sqrt(dd[n] * d2) if dd[n] > 0 else float("nan")
        a = dneg[n] / dd[n] if dd[n] > 0 else 0.0
        best = math.sqrt(max(d2 - dneg[n] ** 2 / dd[n], 0.0) / b2) if dd[n] > 0 else math.sqrt(d2 / b2)
        rows.append({"child": n, "rel_to_base": math.sqrt(e2[n] / b2),
                     "rel_delta_j": math.sqrt(dd[n] / b2), "cos_to_minus_Delta": cos,
                     "alpha_star": a, "best_single_step_rel": best})
    rows.sort(key=lambda r: -r["cos_to_minus_Delta"] if r["cos_to_minus_Delta"] == r["cos_to_minus_Delta"] else 0)
    ident = math.sqrt(d2 / b2)
    # θ_it + α·mean δ  ->  error² = ‖Δ‖² + 2α⟨mean δ, Δ⟩ + α²‖mean δ‖²
    grid = {str(a): math.sqrt(max(d2 - 2 * a * mneg + a * a * m2, 0) / b2) for a in ALPHAS}
    a_opt = mneg / m2 if m2 > 0 else 0.0
    opt = math.sqrt(max(d2 - mneg ** 2 / m2, 0) / b2) if m2 > 0 else ident
    res = {"base_oracle": args.base, "it": args.it, "children": rows,
           "identity_rel": ident, "mean_children_rel": grid.get("1"),
           "extrapolate_grid": grid, "alpha_opt": a_opt, "extrapolate_opt_rel": opt,
           "cos_mean_delta_to_minus_Delta": mneg / math.sqrt(m2 * d2) if m2 > 0 else None}
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    L = [f"# Do fine-tunes of `{args.it}` point back to the base?", "",
         f"- usable children: **{K}**; identity (θ_it alone): **{100*ident:.2f}%** rel. error to base",
         f"- mean of children: **{100*grid['1']:.2f}%**; best θ_it + α·mean δ (oracle α={a_opt:.2f}): "
         f"**{100*opt:.2f}%**; cos(mean δ, −Δ) = **{res['cos_mean_delta_to_minus_Delta'] or float('nan'):.4f}**", "",
         "| child | ‖θ_j−θ_base‖/‖θ_base‖ | ‖δ_j‖/‖θ‖ | cos(δ_j, −Δ) | best α·δ_j step |",
         "|---|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| `{r['child']}` | {100*r['rel_to_base']:.2f}% | {100*r['rel_delta_j']:.2f}% | "
                 f"{r['cos_to_minus_Delta']:.4f} | {100*r['best_single_step_rel']:.2f}% |")
    open(args.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
