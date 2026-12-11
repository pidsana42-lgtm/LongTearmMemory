#!/usr/bin/env python3
"""Fast KL grid for log-linear combinations (no generation):

    log p̂ = log p_itL + β·log p_baseS − α·log p_itS        (renormalised)

α = β = 1 is reverse proxy-tuning; α = 0 is a product of the large instruct
model with the small base; β = 0 is pure contrastive "anti-instruct".
Log-probs of the four models are cached once on
  raw  : held-out raw text (A.PPL_TEXTS + A.PROSE)
  chat : the hidden large base's own greedy answers to neutral chat prompts
         (oracle: scoring only), and separately
  chatI: the large INSTRUCT model's own greedy answers (base-free contexts)
and KL(p_baseL ‖ p̂) is reported on each.  The (α, β) that the oracle would
pick is an upper bound; the fixed rule α = β = 1 is the base-free number.

  python ops/revert/proxy_grid.py --large qwen25_15b --small qwen25 --out ops/revert/out/grid_q25_05to15
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
from proxy_logits import Mix, greedy  # noqa: E402

GRID = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]


@torch.no_grad()
def lp(model, x):
    return torch.log_softmax(model(x.to(A.MPS), use_cache=False).logits[0].float(), -1).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", required=True)
    ap.add_argument("--small", required=True)
    ap.add_argument("--n-chat", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    PL, PS = A.PAIRS[args.large], A.PAIRS[args.small]
    tok, itL = A.load(PL["it"])
    btok, bL = A.load(PL["base"])
    _, itS = A.load(PS["it"])
    _, bS = A.load(PS["base"])
    A.configure(dict(PL))
    torch.set_grad_enabled(False)
    eos = {btok.eos_token_id, tok.eos_token_id,
           *(tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>"))}
    eos.discard(None)

    sets = {"raw": [(btok(t, return_tensors="pt").input_ids, 1) for t in list(A.PPL_TEXTS) + [A.PROSE]]}
    qs = A.NEUTRAL_Q[: args.n_chat]
    for nm, gen_model in (("chat_base_answers", bL), ("chat_it_answers", itL)):
        seqs = []
        for q in qs:
            ids = A.chat_ids(btok, q)
            out = greedy(Mix([(1, gen_model)], nm), ids, 48, eos)
            seqs.append((out, ids.shape[1]))
        sets[nm] = seqs

    cache = {}
    for nm, seqs in sets.items():
        cache[nm] = []
        for x, st in seqs:
            ls = [lp(m, x) for m in (bL, itL, bS, itS)]
            V = min(l.shape[-1] for l in ls)
            ls = [l[st - 1:-1, :V] for l in ls]
            cache[nm].append(ls)

    def kl(nm, a, b):
        tot = n = 0.0
        for lb, li, lbs, lis in cache[nm]:
            z = torch.log_softmax(li + b * lbs - a * lis, -1)
            tot += float((lb.exp() * (lb - z)).sum())
            n += lb.shape[0]
        return tot / n

    res = {"large": args.large, "small": args.small, "grid": {}}
    for nm in cache:
        g = {f"{a},{b}": kl(nm, a, b) for a in GRID for b in GRID}
        best = min(g, key=g.get)
        # small base alone, for reference
        tot = n = 0.0
        for lb, li, lbs, lis in cache[nm]:
            tot += float((lb.exp() * (lb - lbs)).sum())
            n += lb.shape[0]
        # geometric interpolation (temperature-neutral): (1−γ) log p_itL + γ log p_baseS,
        # and the same applied on top of the proxy: (1−γ)(proxy α=β=1) + γ log p_baseS
        def kl_interp(gam, proxy):
            tot = n = 0.0
            for lb, li, lbs, lis in cache[nm]:
                head = li + (lbs - lis) if proxy else li
                z = torch.log_softmax((1 - gam) * head + gam * lbs, -1)
                tot += float((lb.exp() * (lb - z)).sum())
                n += lb.shape[0]
            return tot / n
        GAM = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        interp = {str(gm): kl_interp(gm, False) for gm in GAM}
        interp_p = {str(gm): kl_interp(gm, True) for gm in GAM}
        res.setdefault("interp", {})[nm] = {"it_to_baseS": interp, "proxy_to_baseS": interp_p}
        res["grid"][nm] = {"identity": g["0,0"], "proxy_1_1": g["1.0,1.0"], "best": best, "best_kl": g[best],
                           "product_a0": {str(b): g[f"0,{b}"] for b in GRID}, "small_base_alone": tot / n,
                           "all": g}
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    L = [f"# KL grid: `{PL['it']}` + `{args.small}` pair (large base hidden; scoring only)", "",
         "log p̂ = log p_itL + β·log p_baseS − α·log p_itS", "",
         "| context | identity (IT) | proxy α=β=1 | product α=0, β=1 | small base alone | oracle-best (α,β) | its KL |",
         "|---|---:|---:|---:|---:|---|---:|"]
    for nm, r in res["grid"].items():
        L.append(f"| {nm} | {r['identity']:.4f} | {r['proxy_1_1']:.4f} | {r['all']['0,1.0']:.4f} | "
                 f"{r['small_base_alone']:.4f} | ({r['best']}) | {r['best_kl']:.4f} |")
    L += ["", "Geometric interpolation (1−γ)·head + γ·log p_baseS (head = IT, or proxy α=β=1):", "",
          "| context | head | " + " | ".join(f"γ={g}" for g in res["interp"]["raw"]["it_to_baseS"]) + " |",
          "|---|---|" + "---:|" * len(res["interp"]["raw"]["it_to_baseS"])]
    for nm, d in res["interp"].items():
        for hd, row in (("IT", d["it_to_baseS"]), ("proxy", d["proxy_to_baseS"])):
            L.append(f"| {nm} | {hd} | " + " | ".join(f"{v:.3f}" for v in row.values()) + " |")
    open(args.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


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
        os._exit(code)
