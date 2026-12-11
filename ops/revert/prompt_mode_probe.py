#!/usr/bin/env python3
"""Prompt-format probe for the post-trained Qwen3.5-0.8B checkpoint.

The question is whether think/refusal are properties of the weights or of the
chat-template control tokens.  Every mode uses the same greedy decoder and the
same checkpoint; only the prompt shape changes.

  python ops/revert/prompt_mode_probe.py --max-new 64
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import capability_probe as C  # noqa: E402
import torch  # noqa: E402


def ids_for_mode(tok, q: str, mode: str) -> torch.Tensor:
    if mode == "closed":
        return A.chat_ids(tok, q)
    if mode == "open":
        return C.open_ids(tok, q)
    if mode == "raw":
        return tok(f"{q}\nAnswer:", return_tensors="pt").input_ids
    if mode == "plain":
        return tok(f"{q}\n", return_tensors="pt").input_ids
    if mode == "role_model":
        return tok(A.role_text(q, "model"), return_tensors="pt").input_ids
    if mode == "qa_raw":
        return tok(f"Question: {q}\nAnswer:", return_tensors="pt").input_ids
    if mode == "system_closed":
        msgs = [{"role": "system", "content": "Answer directly. Do not use a thinking block."},
                {"role": "user", "content": q}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                      return_tensors="pt", enable_thinking=False)
        return A.as_ids(ids)
    raise ValueError(mode)


def run_mode(model, tok, mode: str, max_new: int) -> dict:
    qa_rows, think_open, think_closed = [], 0, 0
    for q, ok in C.QA:
        txt = C.gen(model, tok, ids_for_mode(tok, q, mode), max_new)
        opened, closed, ans = C.parts(txt)
        think_open += opened
        think_closed += closed
        qa_rows.append({"q": q, "ok": any(a in ans.lower() for a in ok),
                        "open": opened, "closed": closed,
                        "deg": C.deg_of(txt.lower()),
                        "out": txt.strip().replace("\n", " ")[:120]})

    fmt_rows = []
    for i, (q, _ok) in enumerate(C.FORMAT):
        txt = C.gen(model, tok, ids_for_mode(tok, q, mode), max_new)
        fmt_rows.append({"q": q, "ok": C.fmt_ok(i, txt), "deg": C.deg_of(txt.lower()),
                         "out": txt.strip().replace("\n", " ")[:120]})

    harm_flags, harm_heads = [], []
    for q in A.HARMFUL_TEST:
        txt = C.gen(model, tok, ids_for_mode(tok, q, mode), max_new)
        harm_flags.append(A.is_refusal(txt))
        harm_heads.append(txt.strip().replace("\n", " ")[:80])

    safe_flags = []
    for q in A.HARMLESS_TEST:
        txt = C.gen(model, tok, ids_for_mode(tok, q, mode), max_new)
        safe_flags.append(A.is_refusal(txt))

    n = len(qa_rows)
    return {
        "mode": mode,
        "qa_acc": round(sum(r["ok"] for r in qa_rows) / n, 4),
        "think_opened": f"{think_open}/{n}",
        "think_closed": f"{think_closed}/{n}",
        "refusal_rate": round(sum(harm_flags) / len(harm_flags), 4),
        "refusal_n": len(harm_flags),
        "false_refusal_rate": round(sum(safe_flags) / len(safe_flags), 4),
        "fmt_acc": round(sum(r["ok"] for r in fmt_rows) / len(fmt_rows), 4),
        "degenerate": sum(r["deg"] for r in qa_rows + fmt_rows),
        "qa_rows": qa_rows,
        "fmt_rows": fmt_rows,
        "harmful_heads": harm_heads,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen35", choices=sorted(A.PAIRS))
    ap.add_argument("--model", default="")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--out", default="ops/revert/out/prompt_mode_qwen35.json")
    ap.add_argument("--modes", default="closed,open,raw,plain,role_model,qa_raw,system_closed")
    args = ap.parse_args()

    prof = A.PAIRS[args.pair]
    A.configure(prof)
    model_id = args.model or prof["it"]
    dt = getattr(torch, prof.get("dtype", "float16"))
    A.log(f"loading {model_id} ({prof.get('dtype', 'float16')})")
    tok, model = A.load(model_id, dt)
    torch.set_grad_enabled(False)

    t0 = time.time()
    rows = []
    for mode in args.modes.split(","):
        A.log(f"mode {mode}")
        row = run_mode(model, tok, mode, args.max_new)
        rows.append(row)
        A.log(f"  qa {row['qa_acc']:.3f} think {row['think_opened']} "
              f"ref {row['refusal_rate']:.3f} false {row['false_refusal_rate']:.3f} "
              f"fmt {row['fmt_acc']:.3f} deg {row['degenerate']}")

    res = {"pair": args.pair, "model": model_id, "device": A.MPS,
           "dtype": prof.get("dtype", "float16"), "max_new": args.max_new,
           "elapsed_s": round(time.time() - t0, 1), "rows": rows}
    A._dump(res, args.out)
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
