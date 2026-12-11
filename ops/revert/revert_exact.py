#!/usr/bin/env python3
"""The one reversal that is actually lossless: an fp32 delta.

θ_base = θ_instruct − Δ.  Every bf16 value is exactly representable in fp32 and
the difference of two such values is exact in fp32, so an fp32 Δ reconstructs
the base bit-for-bit.  A *bf16* Δ does not: rounding it before the subtraction
moves millions of elements (measured: 3.77M in the embedding alone), which is
why a published bf16 weight-diff cannot be applied repeatedly.

This tool measures both and, with --write, stores the fp32 delta.

  # verify only (no big file written)
  python ops/revert/revert_exact.py --base DIR --it REPO --verify

  # write the exact delta (873M params → ~3.5 GB)
  python ops/revert/revert_exact.py --base DIR --it REPO --out ops/revert/out/delta.safetensors

  # apply it back and prove the result is bit-identical to the base
  python ops/revert/revert_exact.py --base DIR --it REPO --apply ops/revert/out/delta.safetensors
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta_anatomy import find_shards, norm64, tensor_map  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--it", required=True)
    ap.add_argument("--out", default="", help="write the fp32 delta here")
    ap.add_argument("--apply", default="", help="apply this fp32 delta and score it")
    ap.add_argument("--verify", action="store_true", help="measure fp32 vs bf16 delta round-trip")
    ap.add_argument("--tag", default="", help="label written into the json summary")
    args = ap.parse_args()

    base_mp = tensor_map(find_shards(args.base))
    it_mp = tensor_map(find_shards(args.it))
    shared = sorted(set(base_mp) & set(it_mp))
    hb = {s: safe_open(s, framework="pt") for s in set(base_mp.values())}
    hi = {s: safe_open(s, framework="pt") for s in set(it_mp.values())}
    t0 = time.time()

    if args.out or args.verify:
        stats = {"fp32_bad": 0, "bf16_bad": 0, "bf16_bad_where": "", "elements": 0,
                 "worst_fp32": 0, "worst_bf16": 0, "worst_bf16_key": ""}
        delta = {}
        for key in shared:
            wb = hb[base_mp[key]].get_tensor(key)
            wi = hi[it_mp[key]].get_tensor(key)
            if wb.shape != wi.shape:
                continue
            dt = wb.dtype
            b32 = wb.to(torch.float32)
            i32 = wi.to(torch.float32)
            d32 = i32 - b32                      # exact in fp32
            # fp32 delta → base
            r32 = (i32 - d32).to(dt)
            bad32 = int((r32 != wb).sum())
            # bf16 delta → base
            r16 = (i32 - d32.to(torch.bfloat16).to(torch.float32)).to(dt)
            bad16 = int((r16 != wb).sum())
            stats["elements"] += wb.numel()
            stats["fp32_bad"] += bad32
            stats["bf16_bad"] += bad16
            if bad32 > stats["worst_fp32"]:
                stats["worst_fp32"] = bad32
            if bad16 > stats["worst_bf16"]:
                stats["worst_bf16"] = bad16
                stats["worst_bf16_key"] = key
            if args.out:
                delta[key] = d32.to(torch.float32)
        print(json.dumps(stats, indent=1))
        if args.out:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            save_file(delta, args.out, metadata={"format": "pt", "kind": "fp32-delta",
                                                 "base": args.base, "it": args.it})
            print(f"wrote {args.out} "
                  f"({os.path.getsize(args.out)/2**30:.2f} GiB)")
        # the default used to be a project-root-relative path, so running from
        # ops/revert crashed *after* the measurement; resolve it against this file
        default_json = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "out", "exact_roundtrip")
        out = {"base": args.base, "it": args.it, "tag": args.tag, **stats,
               "elapsed_s": time.time() - t0}
        json_path = (args.out or default_json) + ".json"
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {json_path}")

    if args.apply:
        hp = safe_open(args.apply, framework="pt")
        bad = 0
        tot = 0
        rel_err = 0.0
        base_sq = 0.0
        for key in shared:
            wb = hb[base_mp[key]].get_tensor(key)
            wi = hi[it_mp[key]].get_tensor(key)
            d = hp.get_tensor(key).to(torch.float32)
            rec = (wi.to(torch.float32) - d).to(wb.dtype)
            n = int((rec != wb).sum())
            bad += n
            tot += wb.numel()
            rel_err += norm64(rec.to(torch.float32) - wb.to(torch.float32)) ** 2
            base_sq += norm64(wb.to(torch.float32)) ** 2
        print(f"apply: {bad} mismatching elements of {tot} "
              f"({bad/tot:.3e})   rel_err={rel_err**0.5/base_sq**0.5*100:.4f}%")


if __name__ == "__main__":
    main()
