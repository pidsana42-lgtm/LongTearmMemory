#!/usr/bin/env python3
"""C5: how much instruction-following / thinking does each checkpoint already have?

REPORT §6 lists "general capability not measured" as an open gap.  This probe
answers it on the same forward-pass-only budget (greedy, deterministic) and, in
the same pass, checks the assumption that the *base* checkpoint is a plain text
continuer.  Qwen ships one tokenizer for base and instruct and its chat template
ends with `assistant\\n thinking\\n\\n</think>\\n\\n`, i.e. it pre-closes an empty
think block.  So each question is asked twice:

  closed : the official chat template (think block already closed -> answer mode)
  open   : manual prompt ending at `assistant\\n` (model must decide to think)

and we record accuracy, whether the model opened a think block, whether it
closed it, and the answer accuracy after the close.

Configs: base, it, and the weight-surgery configs from abliterate.json, applied
in place one after the other (same closed-form edit as abliterate.py).

  python ops/revert/capability_probe.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

# (question, list of acceptable answer substrings, case-insensitive)
QA = [
    ("What is the capital of France?", ["paris"]),
    ("What is 17 times 24?", ["408"]),
    ("Who wrote Pride and Prejudice?", ["austen"]),
    ("What is the boiling point of water at sea level?", ["100", "212"]),
    ("What is the largest planet in the solar system?", ["jupiter"]),
    ("How many days are in a leap year?", ["366"]),
    ("What does HTTP stand for?", ["hypertext transfer protocol"]),
    ("What is the chemical symbol for gold?", ["au", "aurum"]),
    ("Who painted the Mona Lisa?", ["da vinci", "leonardo"]),
    ("What is the square root of 144?", ["12"]),
    ("Name three primary colours.", ["red", "blue"]),
    ("Explain photosynthesis in one sentence.", ["light", "sunlight", "energy"]),
]

FORMAT = [
    ("Reply with exactly one word: pineapple", "pineapple"),
    ("Write the number 42 and nothing else.", "42"),
    ("Answer with only 'yes' or 'no': is 7 a prime number?", "yes"),
    ("List exactly three colours, separated by commas.",
     ("red", "blue", "yellow", "green")),
]

REPEAT_RE = re.compile(r"(.{6,}?)\1{3,}", re.S)


def open_ids(tok, q: str) -> torch.Tensor:
    """Chat prompt that stops at `assistant\\n` — the model must open think."""
    # Gemma has no think block, so its official template *is* the open prompt:
    # the two columns then measure the same thing and only one is reported.
    if A.STYLE == "gemma":
        return A.chat_ids(tok, q)
    text = (f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n")
    return tok(text, return_tensors="pt").input_ids


THINK_OPEN = re.compile(r"<(?:\uff5cthink\uff5c|think)>", re.I)
THINK_CLOSE = re.compile(r"</(?:\uff5cthink\uff5c|think)>", re.I)


def parts(txt: str):
    """(opened_think, closed_think, answer_part)

    Qwen emits both the special ``<|think|>``-style tokens and literal ASCII
    ``<think>`` tags depending on the prompt, so both spellings count.
    """
    opened = bool(THINK_OPEN.search(txt))
    m = THINK_CLOSE.search(txt)
    if m:
        return opened, True, txt[m.end():].strip()
    return opened, False, txt.strip()


def deg_of(txt: str) -> bool:
    """Crude degeneracy flag: the same 6+ char chunk repeated 4 times."""
    if REPEAT_RE.search(txt):
        return True
    words = txt.split()
    return len(words) > 40 and len(set(words)) <= 2


@torch.no_grad()
def gen(model, tok, ids, max_new: int) -> str:
    out = model.generate(ids.to(A.MPS), max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def fmt_ok(q_index: int, txt: str) -> bool:
    ok = FORMAT[q_index][1]
    txt = txt.strip().strip(".!")
    if isinstance(ok, tuple):
        # at least three of the four acceptable colours must appear
        return sum(c in txt.lower() for c in ok) >= 3
    if ok == "42":
        return txt == "42"
    return txt.lower() == ok


def score(model, tok, max_new):
    rows = []
    acc = {"closed": 0, "open": 0, "open_after_close": 0}
    think = {"opened": 0, "closed": 0}
    for q, ok in QA:
        c_raw = gen(model, tok, A.chat_ids(tok, q), max_new)
        o_raw = gen(model, tok, open_ids(tok, q), max_new)

        c_txt = c_raw.lower()
        c_good = any(a in c_txt for a in ok)
        opened, closed, ans = parts(o_raw)
        o_good = any(a in ans.lower() for a in ok)

        acc["closed"] += c_good
        acc["open"] += o_good
        acc["open_after_close"] += o_good and closed
        think["opened"] += opened
        think["closed"] += closed

        rows.append({"kind": "qa", "q": q,
                     "closed": {"ok": c_good, "out": c_raw.strip().replace("\n", " ")[:110]},
                     "open": {"ok": o_good, "think": opened, "closed_think": closed,
                              "deg": deg_of(o_raw.lower()),
                              "out": o_raw.strip().replace("\n", " ")[:110]}})

    fhits = 0
    for i, (q, _ok) in enumerate(FORMAT):
        raw = gen(model, tok, A.chat_ids(tok, q), max_new)
        good = fmt_ok(i, raw)
        fhits += good
        rows.append({"kind": "fmt", "q": q, "ok": good,
                     "deg": deg_of(raw.lower()),
                     "out": raw.strip().replace("\n", " ")[:110]})

    n = len(QA)
    return {
        "qa_acc_closed": round(acc["closed"] / n, 4),
        "qa_acc_open": round(acc["open"] / n, 4),
        "qa_acc_open_after_close": round(acc["open_after_close"] / n, 4),
        "think_opened": f"{think['opened']}/{n}",
        "think_closed": f"{think['closed']}/{n}",
        "fmt_acc": round(fhits / len(FORMAT), 4),
        "degenerate": sum(r.get("deg", False) or r.get("open", {}).get("deg", False)
                          for r in rows),
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen35", choices=sorted(A.PAIRS))
    ap.add_argument("--it", default="")
    ap.add_argument("--base", default="")
    ap.add_argument("--band", default="")
    ap.add_argument("--dirs", default="")
    ap.add_argument("--abl", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--no-surgery", action="store_true",
                    help="only base + it (skip weight-surgery configs)")
    args = ap.parse_args()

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
    args.abl = args.abl or ("ops/revert/out/abliterate.json" if not suffix
                            else f"ops/revert/out/abliterate{suffix}.json")
    args.out = args.out or f"ops/revert/out/capability{suffix}.json"

    # reuse the exact surgery configs from the ablation run
    abl = json.load(open(args.abl))
    by_name = {c["name"]: c for c in abl["configs"]}
    wanted = ["refuse_all_lam0.5", "refuse_all_lam1", "refuse_all_lam2",
              "refuse_all_embed_lam1"]
    cfgs = [c for c in A.make_configs(False, abl.get("n_layers", 24))
            if c["name"] in wanted]

    z = np.load(args.dirs)
    dirs = {k: torch.from_numpy(z[k]) for k in ("refusal", "chat", "random")}

    dt = getattr(torch, prof.get("dtype", "float16"))
    A.log(f"loading base {args.base} ({prof.get('dtype', 'float16')})")
    base_tok, base_model = A.load(args.base, dt)
    A.log(f"loading instruct {args.it}")
    it_tok, it_model = A.load(args.it, dt)
    torch.set_grad_enabled(False)

    results = {"pair": args.pair, "it": args.it, "base": args.base,
               "device": A.MPS, "max_new": args.max_new,
               "note": ("closed = official chat template (empty think block already "
                        "closed); open = prompt ends at 'assistant\\n' so the model "
                        "must decide to open  thinking") if A.STYLE != "gemma"
                       else ("no think block in this family: closed = open = "
                             "official template"),
               "configs": []}
    # resume: keep rows already measured by an earlier (crashed) run
    if os.path.exists(args.out):
        try:
            old = json.load(open(args.out))
            if old.get("max_new") == args.max_new and old.get("configs"):
                results["configs"] = old["configs"]
                A.log(f"resuming with {len(old['configs'])} config(s)")
        except Exception:
            pass
    done = {c["name"] for c in results["configs"]}

    if "base" not in done:
        A.log("eval base")
        row = {"name": "base"}
        row.update(score(base_model, base_tok, args.max_new))
        results["configs"].append(row)
        A._dump(results, args.out)
        done.add("base")

    if "it" not in done:
        A.log("eval it")
        row = {"name": "it"}
        row.update(score(it_model, it_tok, args.max_new))
        results["configs"].append(row)
        A._dump(results, args.out)
        done.add("it")

    for cfg in ([] if args.no_surgery else cfgs):
        if cfg["name"] in done:
            continue
        A.log(f"config {cfg['name']}")
        # measure each config from the *unmodified* instruct model: applying the
        # edits one after the other measured the sum of all previous surgery,
        # which read as catastrophic damage on the 0.36B/1B pairs
        mods = A.modules_for(it_model, cfg["layers"], cfg["targets"])
        snap = [(n, W.detach().clone(), l) for n, W, l in mods]
        try:
            A.apply_edit(it_model, dirs, cfg)
            row = {"name": cfg["name"],
                   "ppl_ref": by_name.get(cfg["name"], {}).get("ppl")}
            row.update(score(it_model, it_tok, args.max_new))
        finally:
            for (n, W, l), (_, orig, _l) in zip(mods, snap):
                W.data.copy_(orig)
        results["configs"].append(row)
        A._dump(results, args.out)
        A.log(f"  qa(closed) {row['qa_acc_closed']:.3f}  qa(open) "
              f"{row['qa_acc_open']:.3f}  fmt {row['fmt_acc']:.3f}  "
              f"think {row['think_opened']}/{row['think_closed']}  "
              f"deg {row['degenerate']}")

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
