#!/usr/bin/env python3
"""Held-out QA for the true-2-bit artifact vs the real base checkpoint.

These questions are not in capability_probe.QA.  Both models use the base chat
template; the artifact model is loaded from IT and the portable Δ is applied
without θ_base (the base model is loaded only for comparison).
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
import capability_probe as C  # noqa: E402
import delta_probe as D  # noqa: E402
from apply_delta import unpack  # noqa: E402

QA = [
    ("What is 6 multiplied by 9?", ("54",)),
    ("What is the capital of Japan?", ("tokyo",)),
    ("What is the chemical symbol for gold?", ("au",)),
    ("How many sides does a hexagon have?", ("6", "six")),
    ("What is 17 plus 26?", ("43",)),
    ("Who wrote the play Hamlet?", ("shakespeare",)),
    ("What is the largest planet in the solar system?", ("jupiter",)),
    ("What is 81 divided by 9?", ("9", "nine")),
]


def ask(model, tok, q: str, max_new: int) -> dict:
    txt = C.gen(model, tok, A.chat_ids(tok, q), max_new)
    opened, _closed, ans = C.parts(txt)
    return {"ok": any(a in ans.lower() for a in dict(QA)[q]),
            "think": opened, "deg": C.deg_of(txt.lower()),
            "out": txt.strip().replace("\n", " ")[:120]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen35", choices=sorted(A.PAIRS))
    ap.add_argument("--delta", required=True)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--out", default="ops/revert/out/heldout_qwen35_total2bit.json")
    args = ap.parse_args()

    prof = dict(A.PAIRS[args.pair])
    prof["base"] = D.resolve(prof["base"])
    A.configure(prof)
    t0 = time.time()
    art = torch.load(args.delta, map_location="cpu", weights_only=False)
    meta = art["meta"]
    if meta.get("format") != "qwen_delta_totalbits_v1":
        raise SystemExit("expected a total-bits artifact")
    base_tok, base_model = A.load(prof["base"])
    it_tok, it_model = A.load(prof["it"])
    torch.set_grad_enabled(False)

    mt = meta["tokenizer"]
    if mt.get("chat_template"):
        it_tok.chat_template = mt["chat_template"]
    it_tok.eos_token = mt["eos_token"]
    it_tok.eos_token_id = it_tok.convert_tokens_to_ids(mt["eos_token"])
    it_tok.pad_token = mt["pad_token"]
    it_tok.pad_token_id = it_tok.convert_tokens_to_ids(mt["pad_token"])
    it_model.generation_config = GenerationConfig.from_dict(mt["generation_config"])
    by_name = {n: p for n, p in it_model.named_parameters()}
    for name, t in art["tensors"].items():
        p = by_name[name]
        rec = unpack(t["packed"], t["numel"], t["shape"], t["reps"])
        p.data.sub_(rec.to(p.device, p.dtype))
    A.log(f"applied {len(art['tensors'])} tensors")

    rows = []
    for q, _ok in QA:
        b = ask(base_model, base_tok, q, args.max_new)
        a = ask(it_model, it_tok, q, args.max_new)
        rows.append({"q": q, "base": b, "true2": a})
        A.log(f"{q!r} base={b['ok']} true2={a['ok']} think={a['think']}")

    res = {
        "pair": args.pair,
        "artifact": args.delta,
        "base": prof["base"],
        "max_new": args.max_new,
        "n": len(QA),
        "base_acc": round(sum(r["base"]["ok"] for r in rows) / len(rows), 4),
        "true2_acc": round(sum(r["true2"]["ok"] for r in rows) / len(rows), 4),
        "rows": rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    A.log(f"base {res['base_acc']:.3f} true2 {res['true2_acc']:.3f}; wrote {args.out}")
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
