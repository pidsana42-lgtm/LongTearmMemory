#!/usr/bin/env python3
"""Base-free choice of the mixing weight γ for

    log p̂ = (1−γ)·head + γ·log p_baseS ,   head = log p_itL  or  proxy (α=β=1)

Selection uses ONLY the perplexity of p̂ on held-out natural text (wikitext-2
validation) -- no large-base weights or outputs.  The chosen γ* is then scored
against the hidden large base (oracle, scoring only) on a disjoint text set
(wikitext-2 test) and on the base's own greedy chat answers.

  python ops/revert/proxy_gamma.py --large qwen3_17b --small qwen3 --out ops/revert/out/gamma_q3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
from proxy_logits import Mix, greedy  # noqa: E402

GAM = [round(0.1 * i, 1) for i in range(11)]
HEADS = ("IT", "proxy")


@torch.no_grad()
def lp(model, x):
    return torch.log_softmax(model(x.to(A.MPS), use_cache=False).logits[0].float(), -1).cpu()


def wiki(split, n, tok, maxlen):
    # pre-extracted from Salesforce/wikitext wikitext-2-raw-v1 (paragraphs > 400 chars)
    texts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wikitext2_sel_test.json")))[split]
    return [tok(t, return_tensors="pt").input_ids[:, :maxlen] for t in texts[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", required=True)
    ap.add_argument("--small", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--maxlen", type=int, default=192)
    ap.add_argument("--n-chat", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    PL, PS = A.PAIRS[args.large], A.PAIRS[args.small]
    tok, itL = A.load(PL["it"])
    btok, bL = A.load(PL["base"])  # ORACLE: scoring only
    _, itS = A.load(PS["it"])
    _, bS = A.load(PS["base"])
    A.configure(dict(PL))
    torch.set_grad_enabled(False)
    eos = {btok.eos_token_id, tok.eos_token_id,
           *(tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>"))}
    eos.discard(None)

    sel = [(x, 1) for x in wiki("validation", args.n, btok, args.maxlen)]
    test = [(x, 1) for x in wiki("test", args.n, btok, args.maxlen)]
    chat = []
    for q in A.NEUTRAL_Q[: args.n_chat]:
        ids = A.chat_ids(btok, q)
        chat.append((greedy(Mix([(1, bL)], "b"), ids, 48, eos), ids.shape[1]))

    def heads(li, lbs, lis):
        return {"IT": li, "proxy": li + lbs - lis}

    def stats(seqs, need_kl):
        acc = {(h, g): [0.0, 0.0] for h in HEADS for g in GAM}  # nll, kl
        acc_ref = {"IT": [0.0, 0.0], "baseS": [0.0, 0.0], "baseL": [0.0, 0.0]}
        n = 0
        for x, st in seqs:
            ls = [lp(m, x) for m in (bL, itL, bS, itS)] if need_kl else [None] + [lp(m, x) for m in (itL, bS, itS)]
            V = min(l.shape[-1] for l in ls if l is not None)
            ls = [None if l is None else l[st - 1:-1, :V] for l in ls]
            lb, li, lbs, lis = ls
            tgt = x[0, st:]
            n += tgt.shape[0]
            for h, hd in heads(li, lbs, lis).items():
                for g in GAM:
                    z = torch.log_softmax((1 - g) * hd + g * lbs, -1)
                    acc[(h, g)][0] -= float(z.gather(1, tgt[:, None]).sum())
                    if need_kl:
                        acc[(h, g)][1] += float((lb.exp() * (lb - z)).sum())
            if need_kl:
                for k, z in (("IT", li), ("baseS", lbs), ("baseL", lb)):
                    acc_ref[k][0] -= float(z.gather(1, tgt[:, None]).sum())
                    acc_ref[k][1] += float((lb.exp() * (lb - z)).sum())
        return ({f"{h}|{g}": {"ppl": math.exp(a[0] / n), "kl": a[1] / n} for (h, g), a in acc.items()},
                {k: {"ppl": math.exp(a[0] / n), "kl": a[1] / n} for k, a in acc_ref.items()})

    S, _ = stats(sel, False)
    T, Tref = stats(test, True)
    C, Cref = stats(chat, True)
    pick = {h: min(GAM, key=lambda g: S[f"{h}|{g}"]["ppl"]) for h in HEADS}
    res = {"large": args.large, "small": args.small, "select": S, "test": T, "test_ref": Tref,
           "chat": C, "chat_ref": Cref, "pick": pick}
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    L = [f"# Base-free γ by held-out PPL: `{PL['it']}` + `{args.small}` (large base hidden)", "",
         f"Selection: wikitext-2 validation ({args.n}×≤{args.maxlen} tok), PPL only.  "
         f"Scoring: wikitext-2 test + base greedy chat answers, KL(p_baseL‖p̂).", "",
         "| row | γ | sel PPL | test KL | test PPL | chat KL |", "|---|---:|---:|---:|---:|---:|"]
    L.append(f"| θ_it large | – | – | {Tref['IT']['kl']:.4f} | {Tref['IT']['ppl']:.2f} | {Cref['IT']['kl']:.4f} |")
    L.append(f"| θ_base small | – | – | {Tref['baseS']['kl']:.4f} | {Tref['baseS']['ppl']:.2f} | {Cref['baseS']['kl']:.4f} |")
    for h in HEADS:
        g = pick[h]
        k = f"{h}|{g}"
        L.append(f"| **{h}→baseS, γ* (PPL-picked)** | {g} | {S[k]['ppl']:.2f} | {T[k]['kl']:.4f} | "
                 f"{T[k]['ppl']:.2f} | {C[k]['kl']:.4f} |")
        bt = min(GAM, key=lambda gg: T[f"{h}|{gg}"]["kl"])
        bc = min(GAM, key=lambda gg: C[f"{h}|{gg}"]["kl"])
        L.append(f"| {h}→baseS, oracle-best | test {bt} / chat {bc} | – | {T[f'{h}|{bt}']['kl']:.4f} | – | "
                 f"{C[f'{h}|{bc}']['kl']:.4f} |")
    L.append(f"| θ_base large (oracle) | – | – | 0 | {Tref['baseL']['ppl']:.2f} | 0 |")
    L += ["", "Full sweep (sel PPL / test KL / chat KL):", "", "| head | " + " | ".join(f"γ={g}" for g in GAM) + " |",
          "|---|" + "---:|" * len(GAM)]
    for h in HEADS:
        L.append(f"| {h} | " + " | ".join(f"{S[f'{h}|{g}']['ppl']:.1f} / {T[f'{h}|{g}']['kl']:.3f} / "
                                           f"{C[f'{h}|{g}']['kl']:.3f}" for g in GAM) + " |")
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
