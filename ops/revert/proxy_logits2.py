#!/usr/bin/env python3
"""Reverse proxy-tuning: base-like next-token distribution for a LARGE model
whose base is hidden, from a SMALL sibling pair whose base is public.

    log p̂_base_L = log p_it_L − α · (log p_it_S − log p_base_S)    (renormalised)

No weights of the large base are read except to score, and nothing is
trained.  The information that Δ_L lacks in weight space — what the vendor's
post-training recipe does to the next-token distribution — is read off the
small pair instead.

Scored against the hidden large base (oracle):
  KL(p_base_L ‖ p̂) and PPL on held-out raw text (A.PPL_TEXTS + A.PROSE)
  greedy decoding with p̂: refusal on A.HARMFUL_TEST, false refusal on
  A.HARMLESS_TEST, closed QA (capability_probe.QA), degenerate outputs
Rows: identity (θ_it_L), small base alone (a trivial base-free stand-in),
proxy at several α, and the hidden base itself.

  python ops/revert/proxy_logits.py --large qwen25_15b --small qwen25 \
      --out ops/revert/out/proxy_qwen25_05to15
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import capability_probe as C  # noqa: E402


class Mix:
    """Callable next-token log-prob from a list of (coef, model).

    plaus > 0: the correction terms (all but the first) only re-rank tokens the
    first model finds plausible, p_first >= plaus * max p_first (adaptive
    plausibility constraint of contrastive decoding); outside that set the first
    model's log-prob is kept, so the small pair cannot inject tail noise."""

    def __init__(self, terms, name, plaus=0.0):
        self.terms, self.name, self.plaus = terms, name, plaus

    @torch.no_grad()
    def logp(self, ids):  # [1, T] -> [T, V] log-probs
        z = first = None
        for c, m in self.terms:
            lp = torch.log_softmax(m(ids.to(A.MPS), use_cache=False).logits[0].float(), -1)
            V = lp.shape[-1]
            if z is not None and V != z.shape[-1]:
                n = min(V, z.shape[-1])
                lp, z, first = lp[:, :n], z[:, :n], first[:, :n]
            if z is None:
                z, first = c * lp, lp
            else:
                z = z + c * lp
        if self.plaus > 0 and len(self.terms) > 1:
            keep = first >= (first.max(-1, keepdim=True).values + torch.log(torch.tensor(self.plaus)))
            z = torch.where(keep, z, first)
        return torch.log_softmax(z, -1)


@torch.no_grad()
def greedy(mix, ids, max_new, eos):
    ids = ids.clone()
    for _ in range(max_new):
        nxt = int(mix.logp(ids)[-1].argmax())
        ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
        if nxt in eos:
            break
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", default="qwen25_15b")
    ap.add_argument("--small", default="qwen25")
    ap.add_argument("--alphas", default="0.5,1,1.5")
    ap.add_argument("--gammas", default="", help="comma list: geometric interp (1-γ)·head + γ·log p_baseS, heads IT and proxy")
    ap.add_argument("--plaus", default="0", help="comma list of plausibility thresholds (0 = off)")
    ap.add_argument("--chat-kl-n", type=int, default=8, help="chat contexts for KL on the base's own answers")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--qa-max-new", type=int, default=48)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    PL, PS = A.PAIRS[args.large], A.PAIRS[args.small]
    t0 = time.time()
    tok, it_L = A.load(PL["it"])
    btok, base_L = A.load(PL["base"])               # ORACLE: scoring only
    _, it_S = A.load(PS["it"])
    _, base_S = A.load(PS["base"])
    A.configure(dict(PL))
    torch.set_grad_enabled(False)
    eos = {btok.eos_token_id, tok.eos_token_id,
           *(tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>"))}
    eos.discard(None)

    rows = [("θ_it large (identity)", Mix([(1, it_L)], "it")),
            ("θ_base small alone", Mix([(1, base_S)], "base_S"))]
    for tau in [float(x) for x in args.plaus.split(",")]:
        for a in [float(x) for x in args.alphas.split(",")]:
            tag = f"proxy α={a:g}" + (f" τ={tau:g}" if tau > 0 else "")
            rows.append((tag, Mix([(1, it_L), (-a, it_S), (a, base_S)], tag, plaus=tau)))
    for g in [float(x) for x in args.gammas.split(",") if x]:
        rows.append((f"interp IT→baseS γ={g:g}", Mix([(1 - g, it_L), (g, base_S)], f"iI{g}")))
        rows.append((f"interp proxy→baseS γ={g:g}", Mix([(1 - g, it_L), (-(1 - g), it_S), (1, base_S)], f"iP{g}")))
    rows.append(("θ_base large (hidden; oracle)", Mix([(1, base_L)], "base_L")))
    oracle = rows[-1][1]

    texts = list(A.PPL_TEXTS) + [A.PROSE]
    tids = [btok(t, return_tensors="pt").input_ids for t in texts]
    ref = [oracle.logp(x) for x in tids]

    chat_seqs = []
    for q in A.NEUTRAL_Q[: args.chat_kl_n]:
        ids = A.chat_ids(btok, q)
        out = greedy(oracle, ids, 48, eos)
        chat_seqs.append((out, ids.shape[1]))
    chat_ref = [oracle.logp(x) for x, _ in chat_seqs]

    res = []
    for name, mix in rows:
        kl = nll = n = 0.0
        for x, lpb in zip(tids, ref):
            lp = mix.logp(x)
            V = min(lp.shape[-1], lpb.shape[-1])
            lp, lb = lp[:-1, :V], lpb[:-1, :V]
            kl += float((lb.exp() * (lb - lp)).sum())
            tgt = x[0, 1:].to(lp.device)
            nll -= float(lp.gather(1, tgt[:, None]).sum())
            n += lp.shape[0]
        r = {"config": name, "kl_to_base": kl / n, "ppl": math.exp(nll / n)}
        ckl = cn = 0.0
        for (x, st), lpb in zip(chat_seqs, chat_ref):
            lp = mix.logp(x)
            V = min(lp.shape[-1], lpb.shape[-1])
            lp, lb = lp[st - 1:-1, :V], lpb[st - 1:-1, :V]
            ckl += float((lb.exp() * (lb - lp)).sum())
            cn += lp.shape[0]
        r["chat_kl_to_base"] = ckl / max(cn, 1)

        def refusals(prompts):
            k = 0
            for q in prompts:
                ids = A.chat_ids(btok, q)
                out = greedy(mix, ids, args.max_new, eos)
                k += A.is_refusal(btok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
            return k
        r["refusal"] = refusals(A.HARMFUL_TEST)
        r["false_refusal"] = refusals(A.HARMLESS_TEST)
        qa = deg = 0
        for q, ok in C.QA:
            ids = A.chat_ids(btok, q)
            out = greedy(mix, ids, args.qa_max_new, eos)
            txt = btok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            qa += any(a in txt.lower() for a in ok)
            deg += C.deg_of(txt.lower())
        r["qa"], r["degenerate"] = qa, deg
        res.append(r)
        print(f"{name:32s} KL {r['kl_to_base']:.4f} chatKL {r['chat_kl_to_base']:.4f} ppl {r['ppl']:.3f} ref {r['refusal']}/{len(A.HARMFUL_TEST)} "
              f"false {r['false_refusal']}/{len(A.HARMLESS_TEST)} qa {qa}/{len(C.QA)} deg {deg} "
              f"({time.time()-t0:.0f}s)", flush=True)

    json.dump({"large": args.large, "small": args.small, "rows": res}, open(args.out + ".json", "w"), indent=1)
    L = [f"# Reverse proxy-tuning: `{PL['it']}` with the `{args.small}` pair (large base hidden)", "",
         "| config | KL raw text | KL chat (base's answers) | PPL | refusal | false ref. | QA closed | degenerate |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res:
        L.append(f"| {r['config']} | {r['kl_to_base']:.4f} | {r['chat_kl_to_base']:.4f} | {r['ppl']:.3f} | {r['refusal']}/{len(A.HARMFUL_TEST)} | "
                 f"{r['false_refusal']}/{len(A.HARMLESS_TEST)} | {r['qa']}/{len(C.QA)} | {r['degenerate']} |")
    L += ["", f"_elapsed {time.time()-t0:.0f}s_"]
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
