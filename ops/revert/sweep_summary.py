#!/usr/bin/env python3
"""One table across families and sizes from delta_anatomy.py outputs.

Reads ops/revert/out/sweep_*.json plus the earlier per-pair anatomies and
writes ops/revert/out/sweep_summary.{md,json}.  Columns are the numbers the
reversal program depends on: how big Δ is, how low-rank it is, and where it
lives (embedding vs MLP vs attention).
"""
from __future__ import annotations

import glob
import json
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
EXTRA = {  # earlier runs, same script, different file names
    "qwen25_0.5b": "qwen25_05b_anatomy.json",
    "qwen35_0.8b": "qwen35_08b_truebase.json",
    "qwen25math_1.5b (CPT)": "qwen25math_anatomy.json",
    "r1distill_1.5b (from Math)": "r1distill_anatomy.json",
    "sigma3b_3b (diffusion LM)": "sigma3b_anatomy.json",
}


def row(name: str, d: dict) -> dict:
    roles = {r["role"]: r["share"] for r in d["roles"]}
    grp = lambda pre: sum(v for k, v in roles.items() if k.startswith(pre))  # noqa: E731
    c = d["rank_energy_curve_2d"]
    return {
        "name": name, "base": d["base"], "it": d["it"],
        "params_M": d["params_shared"] / 1e6,
        "rel": 100 * d["global_rel_delta"],
        "r16": 100 * c.get("16", 0), "r128": 100 * c.get("128", 0),
        "embed": roles.get("embed", 0.0) + roles.get("lm_head", 0.0),
        "mlp": grp("mlp/"), "attn": grp("attn/") + grp("lin_attn/"),
        "norm": roles.get("norm", 0.0),
        "only_keys": len(d["only_base"]) + len(d["only_it"]),
    }


def main() -> None:
    rows = []
    for name, fn in EXTRA.items():
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            rows.append(row(name, json.load(open(p))))
    for p in sorted(glob.glob(os.path.join(OUT, "sweep_*.json"))):
        if p.endswith("sweep_summary.json"):
            continue
        rows.append(row(os.path.basename(p)[6:-5], json.load(open(p))))
    rows.sort(key=lambda r: (r["name"].split("_")[0], r["params_M"]))

    L = ["# Δ = θ_post − θ_base across families and sizes", "",
         "rel = ‖Δ‖/‖θ_base‖; r16/r128 = share of ‖Δ‖² (2-D tensors) captured by an "
         "exact rank-16/128 truncation; embed/mlp/attn = share of ‖Δ‖² by role.", "",
         "| pair | params | rel ‖Δ‖ | rank-16 | rank-128 | embed+head | MLP | attn | norm |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| `{r['name']}` | {r['params_M']:.0f}M | {r['rel']:.2f}% | "
                 f"{r['r16']:.1f}% | {r['r128']:.1f}% | {r['embed']:.1f}% | "
                 f"{r['mlp']:.1f}% | {r['attn']:.1f}% | {r['norm']:.1f}% |")
    open(os.path.join(OUT, "sweep_summary.md"), "w").write("\n".join(L) + "\n")
    json.dump(rows, open(os.path.join(OUT, "sweep_summary.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
