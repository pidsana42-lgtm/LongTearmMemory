#!/usr/bin/env python3
"""Does the premise of a Newton step back to the base hold? (diagnostic, no update applied, 2026-12-11)

Newton reversion assumes g(post) = grad L_pre(theta_post) ~ H Delta, which needs
  (a) the base to be stationary for the raw-text loss: |g(0)| << |g(1)|,
  (b) the gradient to be linear along theta(t) = theta_base + t * Delta: g(0.5) ~ (g(0) + g(1)) / 2,
  (c) quadratic consistency: g(1).Delta ~ 2 (L(1) - L(0)) when g(0) ~ 0.
Gradients are on the same raw WikiText-103 batches at t = 0, 0.5, 1. Signal norms are noise-corrected with two
independent halves: |E g|^2 ~ g_h1 . g_h2. The base is used here only as a diagnostic, never as an estimator input.

  python newton_probe.py --base Qwen/Qwen2.5-0.5B --post Qwen/Qwen2.5-0.5B-Instruct --out newton_q25
"""
import argparse
import gc
import json
import math

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

TS = (0.0, 0.5, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--nseq", type=int, default=32)
    ap.add_argument("--seqlen", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    paras = [t for t in ds.select(range(20000))["text"] if len(t) > 200]
    ids = []
    for i in range(0, len(paras), 500):
        ids += tok("\n".join(paras[i:i + 500])).input_ids
        if len(ids) > a.nseq * a.seqlen:
            break
    seqs = torch.tensor(ids[:a.nseq * a.seqlen]).view(a.nseq, 1, a.seqlen)

    post_sd = {n: p.detach().to(torch.bfloat16) for n, p in
               AutoModelForCausalLM.from_pretrained(a.post, dtype=torch.bfloat16).named_parameters()}
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    params = dict(model.named_parameters())
    base_sd = {n: p.detach().to(torch.bfloat16).clone() for n, p in params.items()}
    names = [n for n in params if n in post_sd]
    losses, split = {}, {}
    half = a.nseq // 2
    for t in TS:
        with torch.no_grad():
            for n in names:
                params[n].copy_(base_sd[n].float() + t * (post_sd[n].float() - base_sd[n].float()))
        hs, tot = [], 0.0
        for part in (seqs[:half], seqs[half:]):
            model.zero_grad(set_to_none=True)
            for s in part:
                out = model(s, labels=s)
                (out.loss / len(part)).backward()
                tot += out.loss.item() / a.nseq
            hs.append({n: params[n].grad.detach().to(torch.bfloat16) for n in names})
        losses[t] = tot
        split[t] = sum(float((hs[0][n].double() * hs[1][n].double()).sum()) for n in names)
        g = {n: ((hs[0][n].float() + hs[1][n].float()) / 2).to(torch.bfloat16) for n in names}
        del hs
        torch.save(g, f"/content/g_{t}.pt")
        del g
        model.zero_grad(set_to_none=True)
        gc.collect()
        print(f"t={t} loss {tot:.4f} signal |g|^2 {split[t]:.4e}", flush=True)
    del model, params
    gc.collect()

    G = {t: torch.load(f"/content/g_{t}.pt") for t in TS}

    def dot(x, y):
        return sum(float((x[n].double() * y[n].double()).sum()) for n in names)

    D = {n: (post_sd[n].double() - base_sd[n].double()) for n in names[:0]}  # computed lazily below
    gD = {t: sum(float((G[t][n].double() * (post_sd[n].double() - base_sd[n].double())).sum()) for n in names) for t in TS}
    DD = sum(float(((post_sd[n].double() - base_sd[n].double()) ** 2).sum()) for n in names)
    g0, g1, gm = G[0.0], G[1.0], G[0.5]
    n0, n1 = math.sqrt(dot(g0, g0)), math.sqrt(dot(g1, g1))
    lin_num = math.sqrt(sum(float(((gm[n].double() - (g0[n].double() + g1[n].double()) / 2) ** 2).sum()) for n in names))
    diff = math.sqrt(sum(float(((g1[n].double() - g0[n].double()) ** 2).sum()) for n in names))
    cos_diff_g1 = sum(float(((g1[n].double() - g0[n].double()) * g1[n].double()).sum()) for n in names) / (diff * n1)
    res = {
        "base": a.base, "post": a.post, "tokens": int(seqs.numel()), "loss": losses,
        "signal_norm": {t: math.sqrt(max(split[t], 0.0)) for t in TS},
        "raw_norm": {"0": n0, "1": n1},
        "(a) |g0|/|g1| raw": n0 / n1,
        "(a) |g0|/|g1| signal (noise-corrected)": math.sqrt(max(split[0.0], 0)) / math.sqrt(max(split[1.0], 1e-300)),
        "(b) nonlinearity |g(.5)-(g0+g1)/2| / |g1-g0|": lin_num / diff,
        "cos(g1-g0, g1)": cos_diff_g1,
        "directional derivative g(t).Delta": gD,
        "(c) g1.Delta vs 2(L1-L0)": [gD[1.0], 2 * (losses[1.0] - losses[0.0])],
        "cos(g1, Delta)": gD[1.0] / (n1 * math.sqrt(DD)),
        "trapezoid check L1-L0 vs (gD0+4gD.5+gD1)/6": [losses[1.0] - losses[0.0], (gD[0.0] + 4 * gD[0.5] + gD[1.0]) / 6],
    }
    json.dump(res, open(a.out + ".json", "w"), indent=1, default=str)
    md = [f"# Newton-premise diagnostic: `{a.base}` -> `{a.post}` ({res['tokens']} raw tokens)", ""]
    for k, v in res.items():
        if k not in ("base", "post", "tokens"):
            md.append(f"- {k}: {v}")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
