#!/usr/bin/env python3
"""Apply a portable total-bit Δ artifact to IT without needing θ_base.

The base is needed only when the artifact is built.  This loader uses the IT
checkpoint, sets the artifact's chat template/eos/generation config, subtracts
the stored Δ̂ from every named parameter, then optionally evaluates prompt modes
and saves a merged model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from transformers import GenerationConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import prompt_mode_probe as P  # noqa: E402


def unpack(packed: torch.Tensor, numel: int, shape, reps: torch.Tensor):
    b = packed.to(torch.int64)
    codes = torch.stack([(b >> 0) & 3, (b >> 2) & 3,
                         (b >> 4) & 3, (b >> 6) & 3], dim=1).reshape(-1)[:numel]
    sign = torch.where((codes & 2) != 0, -1.0, 1.0)
    rec = sign * reps[(codes & 1).long()]
    return rec.reshape(tuple(shape))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen35", choices=sorted(A.PAIRS))
    ap.add_argument("--model", default="", help="IT checkpoint/path (default profile)")
    ap.add_argument("--delta", required=True, help=".pt produced by export_delta.py")
    ap.add_argument("--eval", action="store_true", help="run prompt modes")
    ap.add_argument("--modes", default="closed,system_closed,open")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--out", default="ops/revert/out/apply_delta_eval.json")
    ap.add_argument("--save-dir", default="", help="optional merged HF checkpoint")
    args = ap.parse_args()

    prof = dict(A.PAIRS[args.pair])
    A.configure(prof)
    t0 = time.time()
    art = torch.load(args.delta, map_location="cpu", weights_only=False)
    meta = art["meta"]
    if meta.get("format") != "qwen_delta_totalbits_v1":
        raise SystemExit(f"unknown artifact format: {meta.get('format')}")
    A.log(f"artifact {args.delta} bits={meta['bits']} w_rel={meta['w_rel']*100:.2f}%")

    tok, model = A.load(args.model or prof["it"])
    torch.set_grad_enabled(False)
    mt = meta["tokenizer"]
    if mt.get("chat_template"):
        tok.chat_template = mt["chat_template"]
    if mt.get("eos_token"):
        tok.eos_token = mt["eos_token"]
        tok.eos_token_id = meta_tok_id = tok.convert_tokens_to_ids(mt["eos_token"])
    if mt.get("pad_token"):
        tok.pad_token = mt["pad_token"]
        tok.pad_token_id = tok.convert_tokens_to_ids(mt["pad_token"])
    model.generation_config = GenerationConfig.from_dict(mt["generation_config"])
    A.log(f"tokenizer eos={tok.eos_token!r} id={tok.eos_token_id} "
          f"pad={tok.pad_token!r}")

    by_name = {n: p for n, p in model.named_parameters()}
    missing = [n for n in art["tensors"] if n not in by_name]
    if missing:
        raise SystemExit(f"artifact names absent from model: {missing[:5]}")
    applied = 0
    for name, t in art["tensors"].items():
        p = by_name[name]
        rec = unpack(t["packed"], t["numel"], t["shape"], t["reps"])
        p.data.sub_(rec.to(p.device, p.dtype))
        applied += t["numel"]
    A.log(f"applied {len(art['tensors'])} tensors / {applied:,} params")

    res = {"artifact": args.delta, "meta": meta, "applied_params": applied,
           "rows": []}
    if args.eval:
        for mode in args.modes.split(","):
            A.log(f"mode {mode}")
            row = P.run_mode(model, tok, mode, args.max_new)
            res["rows"].append(row)
            A.log(f"  qa {row['qa_acc']:.4f} think {row['think_opened']} "
                  f"ref {row['refusal_rate']:.4f} fmt {row['fmt_acc']:.4f} "
                  f"deg {row['degenerate']}")

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        model.save_pretrained(args.save_dir)
        tok.save_pretrained(args.save_dir)
        with open(os.path.join(args.save_dir, "delta_meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        A.log(f"saved merged checkpoint to {args.save_dir}")

    if args.eval:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        A.log(f"wrote {args.out}")
    sys.stdout.flush()
    os._exit(0)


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
