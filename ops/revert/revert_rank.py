#!/usr/bin/env python3
"""Behavioral test of low-rank Delta: theta_it - Delta_r vs base.

The report's rank curve measures *energy*, not behavior.  This script applies an
exact rank-r truncation of the true delta to every language-model 2-D tensor
(1-D tensors and, by default, embeddings are copied from base exactly), then
measures refusal, PPL, lens JS, and think-block behavior.  `full` is the control
that must reproduce the base model.

  python ops/revert/revert_rank.py --smoke
  python ops/revert/revert_rank.py --ranks 8,32,128
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import capability_probe as C  # noqa: E402
import torch  # noqa: E402


def _selected(name: str) -> bool:
    return not ("visual" in name or ".mtp." in name or name.startswith("mtp."))


def _sq(x: torch.Tensor) -> float:
    return float(torch.sum(x * x))


def _lowrank(d: torch.Tensor, r: int | None) -> torch.Tensor:
    maxr = min(d.shape)
    if r is None or r >= maxr:
        return d
    if maxr <= 256 or d.numel() <= 1_000_000 or 2 * r >= maxr:
        u, s, vh = torch.linalg.svd(d, full_matrices=False)
        return (u[:, :r] * s[:r]) @ vh[:r, :]
    q = min(maxr, r + 20)
    u, s, v = torch.svd_lowrank(d, q=q, niter=4)
    return (u[:, :r] * s[:r]) @ v[:, :r].T


def apply_rank(model, base_params, rank, embed_mode="exact"):
    st = {
        "rank": rank, "n_tensors": 0, "n_ranked": 0, "n_exact": 0,
        "n_params": 0, "exact_numel": 0, "rank_factors": 0,
        "delta_energy": 0.0, "resid_energy": 0.0, "base_energy": 0.0,
        "missing": 0,
    }
    seen = set()
    for name, p in model.named_parameters():
        if not _selected(name):
            continue
        ptr = p.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        pb = base_params.get(name)
        if pb is None or pb.shape != p.shape:
            st["missing"] += 1
            continue
        st["n_tensors"] += 1
        if p.ndim <= 1:
            p.data.copy_(pb.to(p.device, p.dtype))
            st["n_exact"] += 1
            st["exact_numel"] += p.numel()
            continue

        is_embed = (name.endswith("embed_tokens.weight")
                    or name.endswith("lm_head.weight"))
        if is_embed and embed_mode != "rank":
            if embed_mode == "skip":
                continue
            p.data.copy_(pb.to(p.device, p.dtype))
            st["n_exact"] += 1
            st["exact_numel"] += p.numel()
            continue

        w_it = p.detach().float().cpu()
        w_b = pb.detach().float().cpu()
        d = w_it - w_b
        dr = _lowrank(d, rank)
        p.data.copy_((w_it - dr).to(p.device, p.dtype))

        maxr = min(d.shape)
        r_eff = maxr if rank is None else min(rank, maxr)
        st["n_ranked"] += 1
        st["n_params"] += d.numel()
        st["delta_energy"] += _sq(d)
        st["resid_energy"] += _sq(d - dr)
        st["base_energy"] += _sq(w_b)
        st["rank_factors"] += (d.numel() if r_eff >= maxr
                               else r_eff * sum(d.shape))
        del w_it, w_b, d, dr

    st["captured_frac"] = (1.0 - st["resid_energy"] / st["delta_energy"]
                           if st["delta_energy"] else 0.0)
    st["rel_vs_base"] = ((st["resid_energy"] / st["base_energy"]) ** 0.5
                         if st["base_energy"] else 0.0)
    st["storage_mib_fp16"] = round((st["rank_factors"]
                                    + st["exact_numel"]) * 2 / 2 ** 20, 1)
    return st


@torch.no_grad()
def think_probe(model, tok, n: int) -> dict:
    opened = closed = 0
    rows = []
    for q, _ok in C.QA[:n]:
        txt = C.gen(model, tok, C.open_ids(tok, q), 64)
        o, c, _ans = C.parts(txt)
        opened += bool(o)
        closed += bool(c)
        rows.append({"q": q, "open": o, "closed": c,
                     "deg": C.deg_of(txt.lower()),
                     "out": txt.strip().replace("\n", " ")[:80]})
    return {"opened": f"{opened}/{n}", "closed": f"{closed}/{n}", "rows": rows}


def eval_row(model, tok, base_lens, prose_ids, ds, max_new, think_n, name,
             extra=None) -> dict:
    row = {"name": name}
    if extra:
        row.update(extra)
    row.update(A.eval_all(model, tok, base_lens, prose_ids, ds, max_new))
    row["think"] = think_probe(model, tok, think_n)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen35", choices=sorted(A.PAIRS))
    ap.add_argument("--ranks", default="8,32,128")
    ap.add_argument("--embed", default="exact", choices=["exact", "rank", "skip"])
    ap.add_argument("--out", default="")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--think-n", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-full", action="store_true")
    args = ap.parse_args()

    prof = A.PAIRS[args.pair]
    A.configure(prof)
    it_id, base_id = prof["it"], prof["base"]
    dt = getattr(torch, prof.get("dtype", "float16"))
    args.out = args.out or (f"ops/revert/out/revert_rank_{args.pair}"
                            + ("_smoke" if args.smoke else "") + ".json")
    ranks = [] if args.skip_full else [None]
    ranks += [int(x) for x in args.ranks.split(",") if x.strip()]
    think_n = min(args.think_n, 2) if args.smoke else args.think_n

    A.log(f"loading instruct {it_id}")
    it_tok, it_model = A.load(it_id, dt)
    A.log(f"loading base {base_id}")
    _, base_model = A.load(base_id, dt)
    torch.set_grad_enabled(False)

    ds = A.datasets(args.smoke)
    prose_ids = it_tok(A.PROSE, return_tensors="pt").input_ids.to(A.MPS)
    base_lens = A.lens_full(base_model, prose_ids)

    results = {
        "pair": args.pair, "it": it_id, "base": base_id,
        "device": A.MPS, "dtype": prof.get("dtype", "float16"),
        "max_new": args.max_new, "think_n": think_n,
        "smoke": args.smoke, "embed": args.embed,
        "matched_eval": ("base and instruct are both evaluated with the instruct "
                         "tokenizer and chat template; base refusal here can "
                         "differ from out/abliterate*.json, which used the base "
                         "tokenizer with no template"),
        "weight_stats_note": ("captured/rel/storage cover ranked 2-D language "
                              "tensors plus exactly copied 1-D and embed weights; "
                              "visual and mtp tensors are left at instruct values"),
        "configs": [],
    }

    A.log("eval base (matched: instruct tokenizer/template)")
    row = eval_row(base_model, it_tok, base_lens, prose_ids, ds,
                   args.max_new, think_n, "base")
    results["configs"].append(row)
    A._dump(results, args.out)
    A.log(f"  ref {row['refusal_rate']:.3f} ppl {row['ppl']:.3f} "
          f"think {row['think']['opened']}")

    A.log("eval it")
    row = eval_row(it_model, it_tok, base_lens, prose_ids, ds,
                   args.max_new, think_n, "it")
    results["configs"].append(row)
    A._dump(results, args.out)
    A.log(f"  ref {row['refusal_rate']:.3f} ppl {row['ppl']:.3f} "
          f"js4 {row.get('lens_js_band4')} think {row['think']['opened']}")

    A.log("moving base to cpu")
    base_model.to("cpu")
    torch.mps.empty_cache()
    base_params = dict(base_model.named_parameters())
    del it_model
    torch.mps.empty_cache()

    for rank in ranks:
        name = "full" if rank is None else f"rank{rank}"
        A.log(f"config {name}: loading instruct")
        _tok, model = A.load(it_id, dt)
        torch.set_grad_enabled(False)
        t0 = time.time()
        st = apply_rank(model, base_params, rank, args.embed)
        row = eval_row(model, it_tok, base_lens, prose_ids, ds,
                       args.max_new, think_n, name,
                       {"weight": st, "apply_s": round(time.time() - t0, 1)})
        results["configs"].append(row)
        A._dump(results, args.out)
        A.log(f"  ref {row['refusal_rate']:.3f} ppl {row['ppl']:.3f} "
              f"js4 {row.get('lens_js_band4')} think {row['think']['opened']} "
              f"captured {st['captured_frac']:.3f} "
              f"rel {st['rel_vs_base']*100:.2f}% "
              f"storage {st['storage_mib_fp16']} MiB")
        del model
        torch.mps.empty_cache()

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
