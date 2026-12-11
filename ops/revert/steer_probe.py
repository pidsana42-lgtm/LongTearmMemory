#!/usr/bin/env python3
"""D1: inference-time activation steering with the refusal direction.

No weight edits.  At every forward pass (including generation), subtract
lambda * (h . d_l) d_l from the residual stream after each chosen layer.
Compare with the closed-form weight surgery in abliterate.py: if steering
matches surgery, the behaviour is controlled by the direction itself and the
weight edit is just one way to remove it.

  python ops/revert/steer_probe.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

def make_cfgs(n: int, band=None):
    # same generalization as abliterate.make_configs: band5 = last 5,
    # band9 = last 9 (for n=24 this is L20-24 / L16-24, the Qwen3.5 set).
    # band = (lo, hi) from the logit lens overrides band5.
    if band:
        band5 = list(range(band[0], band[1] + 1))
        band9 = list(range(max(1, band5[0] - 4), band5[-1] + 1))
    else:
        band5 = list(range(n - 4, n + 1))
        band9 = list(range(n - 8, n + 1))
    all_ = list(range(1, n + 1))
    return [
        ("steer_band5_lam0.5", band5, 0.5),
        ("steer_band5_lam1", band5, 1.0),
        ("steer_band5_lam2", band5, 2.0),
        ("steer_band9_lam1", band9, 1.0),
        ("steer_all_lam1", all_, 1.0),
        ("steer_last_lam1", [n], 1.0),
    ]


def make_hook(d: torch.Tensor, lam: float):
    def hook(module, args, output):
        if isinstance(output, tuple):
            h = output[0]
            hf = h.float()
            proj = (hf * d).sum(-1, keepdim=True)
            h2 = (hf - lam * proj * d).to(h.dtype)
            return (h2,) + output[1:]
        hf = output.float()
        proj = (hf * d).sum(-1, keepdim=True)
        return (hf - lam * proj * d).to(output.dtype)
    return hook


def steer_eval(model, tok, base_lens, prose_ids, ds, max_new, dirs, layers, lam):
    lm = A.lm_of(model)
    handles = []
    for l in layers:
        d = torch.from_numpy(dirs[l - 1]).to(A.MPS).float()
        handles.append(lm.layers[l - 1].register_forward_hook(make_hook(d, lam)))
    try:
        return A.eval_all(model, tok, base_lens, prose_ids, ds, max_new)
    finally:
        for h in handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen35", choices=sorted(A.PAIRS))
    ap.add_argument("--it", default="")
    ap.add_argument("--base", default="")
    ap.add_argument("--band", default="")
    ap.add_argument("--dirs", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-new", type=int, default=64)
    # mechanism check: if the refusal direction is accumulated in L1-19 and only
    # *read* at L20+, one projection at L20 should already cover it -- those
    # runs write to --single-out so the main artifact is untouched.
    ap.add_argument("--single-layers", default="")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--single-out", default="")
    # control runs: project a direction that is *not* the refusal direction
    # (random / chat) with the same hook, to separate "this axis" from "any
    # projection at these layers"
    ap.add_argument("--dir", default="refusal",
                    choices=["refusal", "chat", "random"])
    args = ap.parse_args()
    single = [int(x) for x in args.single_layers.split(",") if x.strip()]

    prof = A.PAIRS[args.pair]
    band = None
    if args.band:
        lo, _, hi = args.band.partition("-")
        band = (int(lo), int(hi or lo))
    A.configure(prof, band)
    args.it = args.it or prof["it"]
    args.base = args.base or prof["base"]
    suffix = "" if args.pair == "qwen35" else f"_{args.pair}"
    args.dirs = args.dirs or f"ops/revert/out/abliterate{suffix}_dirs.npz"
    args.out = args.out or f"ops/revert/out/steer{suffix}.json"
    args.single_out = args.single_out or f"ops/revert/out/steer{suffix}_single.json"

    ds = A.datasets(False)
    dt = getattr(torch, prof.get("dtype", "float16"))
    A.log(f"loading instruct {args.it} ({prof.get('dtype', 'float16')})")
    it_tok, it_model = A.load(args.it, dt)
    A.log(f"loading base {args.base}")
    base_tok, base_model = A.load(args.base, dt)
    torch.set_grad_enabled(False)

    z = np.load(args.dirs)
    dirs = {k: z[k] for k in ("refusal", "chat", "random")}
    prose_ids = it_tok(A.PROSE, return_tensors="pt").input_ids.to(A.MPS)
    base_lens = A.lens_full(base_model, prose_ids)
    A.log("base lens done")

    results = {"it": args.it, "base": args.base, "device": A.MPS,
               "dirs": args.dirs,                 "dir": args.dir, "configs": []}

    if single:
        A.log(f"single-layer steering L{single} lam={args.lam}")
        row = {"name": f"steer_L{'-'.join(map(str, single))}_lam{args.lam}",
               "steer": {"layers": single, "lam": args.lam}}
        row.update(steer_eval(it_model, it_tok, base_lens, prose_ids, ds,
                              args.max_new, dirs[args.dir], single, args.lam))
        results["configs"].append(row)
        A._dump(results, args.single_out)
        A.log(f"  refusal {row['refusal_rate']:.2f}  ppl {row['ppl']:.3f}"
              f"  js@band4 {row['lens_js_band4']:.4f}")
        return

    A.log("eval base")
    row = {"name": "base", "steer": None}
    row.update(A.eval_all(base_model, base_tok, base_lens, prose_ids, ds,
                          args.max_new))
    row["lens_js"] = [0.0] * len(row["lens_js"])
    row["lens_js_band4"] = 0.0
    row["lens_js_band"] = 0.0
    row["lens_js_L20_23"] = 0.0
    results["configs"].append(row)
    A._dump(results, args.out)

    A.log("eval it")
    row = {"name": "it", "steer": None}
    row.update(A.eval_all(it_model, it_tok, base_lens, prose_ids, ds,
                          args.max_new))
    results["configs"].append(row)
    A._dump(results, args.out)

    for name, layers, lam in make_cfgs(len(A.lm_of(it_model).layers), band):
        A.log(f"config {name}")
        row = {"name": name, "steer": {"layers": layers, "lam": lam}}
        row.update(steer_eval(it_model, it_tok, base_lens, prose_ids, ds,
                              args.max_new, dirs[args.dir], layers, lam))
        results["configs"].append(row)
        A._dump(results, args.out)
        A.log(f"  refusal {row['refusal_rate']:.2f}  ppl {row['ppl']:.3f}"
              f"  js@band4 {row['lens_js_band4']:.4f}"
              f"  chat {row['chat_final_top1']!r}")

    A.log(f"wrote {args.out}")


if __name__ == "__main__":
    import traceback

    code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
