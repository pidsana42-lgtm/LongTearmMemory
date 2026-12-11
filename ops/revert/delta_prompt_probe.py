#!/usr/bin/env python3
"""Measure prompt-mode behaviour of a 2-bit delta-reverted model."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import delta_probe as D  # noqa: E402
import prompt_mode_probe as P  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen35", choices=sorted(A.PAIRS))
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--quant", choices=["mag", "total"], default="mag",
                    help="mag: legacy magnitude bits + sign; total: sign included")
    ap.add_argument("--modes", default="closed,system_closed,open")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--out", default="ops/revert/out/delta_prompt_qwen35")
    args = ap.parse_args()

    prof = dict(A.PAIRS[args.pair])
    prof["base"] = D.resolve(prof["base"])
    A.configure(prof)
    t0 = time.time()
    it_tok, it_model = A.load(prof["it"])
    base_tok, base_model = A.load(prof["base"])
    torch.set_grad_enabled(False)

    base_mp = D.tensor_map(D.find_shards(prof["base"]))
    hb = {s: safe_open(s, framework="pt") for s in set(base_mp.values())}
    base_by_sig = {D.sig(k): k for k in base_mp}
    named = [(n, p, base_by_sig[D.sig(n)]) for n, p in it_model.named_parameters()
             if D.sig(n) in base_by_sig]
    A.log(f"params matched {len(named)}; bits {args.bits}")
    if not named:
        raise SystemExit("no parameter names matched the base checkpoint")

    err2 = base2 = 0.0
    for name, p, base_key in named:
        wb = hb[base_mp[base_key]].get_tensor(base_key)
        if wb.shape != p.shape:
            continue
        d = p.detach().float().cpu() - wb.float()
        q = (D.quantize_total(d, args.bits) if args.quant == "total"
             else D.quantize(d, args.bits))
        p.data.copy_((p.detach().float().cpu() - q).to(p.device, p.dtype))
        rec = p.detach().float().cpu()
        err2 += D.norm64(rec - wb.float()) ** 2
        base2 += D.norm64(wb.float()) ** 2
    w_rel = (err2 / base2) ** 0.5 if base2 else float("nan")
    it_model.generation_config = copy.deepcopy(base_model.generation_config)

    rows = []
    for mode in args.modes.split(","):
        A.log(f"mode {mode}")
        row = P.run_mode(it_model, base_tok, mode, args.max_new)
        rows.append(row)
        A.log(f"  qa {row['qa_acc']:.3f} think {row['think_opened']} "
              f"ref {row['refusal_rate']:.3f} fmt {row['fmt_acc']:.3f} "
              f"deg {row['degenerate']}")

    res = {"pair": args.pair, "model": prof["it"], "base": prof["base"],
           "bits": args.bits, "quant": args.quant, "w_rel": round(w_rel, 6),
           "max_new": args.max_new, "elapsed_s": round(time.time() - t0, 1),
           "rows": rows}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(res, f, indent=1)
    A.log(f"wrote {args.out}.json; w_rel {w_rel*100:.2f}%")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
