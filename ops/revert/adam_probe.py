#!/usr/bin/env python3
"""Adam-preconditioned direction at theta_post vs the way back to the base (measurement only, no update, 2026-12-11).

grad_probe found cos(-g, theta_base - theta_post) ~ 4e-4 for the raw gradient and ~0 for sign(g). This tests the
Adam-like direction: K per-batch gradients g_k on raw WikiText-103, m = mean g_k, v = mean g_k^2,
d = m / (sqrt(v) + eps). Reported: cos(-d, base - post) for several eps, next to raw and sign for the same data.
No parameter is ever updated (a multi-step Adam run on raw text would be continued pretraining, which is excluded).

  python adam_probe.py --base Qwen/Qwen2.5-0.5B --post Qwen/Qwen2.5-0.5B-Instruct --out adam_q25
"""
import argparse
import json
import math

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from grad_probe import group

EPS = (1e-8, 1e-6, 1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--bsz", type=int, default=4)
    ap.add_argument("--seqlen", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.base)
    post = AutoModelForCausalLM.from_pretrained(a.post, dtype=torch.float32)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    paras = [t for t in ds.select(range(20000))["text"] if len(t) > 200]
    ids = []
    for i in range(0, len(paras), 500):
        ids += tok("\n".join(paras[i:i + 500])).input_ids
        if len(ids) > a.K * a.bsz * a.seqlen:
            break
    ids = torch.tensor(ids[:a.K * a.bsz * a.seqlen]).view(a.K, a.bsz, a.seqlen)
    params = [(n, p) for n, p in post.named_parameters()]
    m = {n: torch.zeros_like(p, dtype=torch.bfloat16) for n, p in params}
    v = {n: torch.zeros_like(p, dtype=torch.bfloat16) for n, p in params}
    for k in range(a.K):
        post.zero_grad(set_to_none=True)
        out = post(ids[k], labels=ids[k])
        out.loss.backward()
        with torch.no_grad():
            for n, p in params:
                if p.grad is None:
                    continue
                g = p.grad.float()
                m[n] = (m[n].float() + g / a.K).to(torch.bfloat16)
                v[n] = (v[n].float() + g * g / a.K).to(torch.bfloat16)
        print(f"batch {k} loss {out.loss.item():.3f}", flush=True)
    post.zero_grad(set_to_none=True)
    post.requires_grad_(False)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    bp = dict(base.named_parameters())
    kinds = ["raw", "sign"] + [f"adam eps={e:g}" for e in EPS]
    acc = {}
    CH = 1 << 22
    for n, p in params:
        if n not in bp:
            continue
        M, V = m[n].reshape(-1), v[n].reshape(-1)
        B, P = bp[n].detach().reshape(-1), p.detach().reshape(-1)
        x = np.zeros((len(kinds), 3))
        for i in range(0, M.numel(), CH):
            mm, vv = M[i:i + CH].double(), V[i:i + CH].double()
            back = (B[i:i + CH].double() - P[i:i + CH].double())
            dirs = [mm, torch.sign(mm)] + [mm / (vv.clamp_min(0).sqrt() + e) for e in EPS]
            for j, d in enumerate(dirs):
                x[j] += [-(d @ back).item(), (d @ d).item(), (back @ back).item()]
        keys = [group(n), "ALL"] + ([f"layer {int(n.split('.layers.')[1].split('.')[0]):02d}"] if ".layers." in n else [])
        for k in keys:
            acc[k] = acc.get(k, 0) + x
        del m[n], v[n]
    nparam = sum(bp[n].numel() for n, _ in params if n in bp)
    rows = {k: {kinds[j]: float(x[j, 0] / math.sqrt(x[j, 1] * x[j, 2])) for j in range(len(kinds))} for k, x in acc.items()}
    res = {"base": a.base, "post": a.post, "K": a.K, "tokens": int(ids.numel()), "chance_cos": 1 / math.sqrt(nparam), "groups": rows}
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    md = [f"# Adam-preconditioned direction: `{a.base}` -> `{a.post}`", "",
          f"{a.K} batches x {a.bsz} x {a.seqlen} raw WikiText-103 tokens; chance cos {res['chance_cos']:.1e}; no update is applied", "",
          "| group | " + " | ".join(f"cos({k})" for k in kinds) + " |", "|---|" + "---:|" * len(kinds)]
    for k in ["ALL", "embed/head", "attn", "mlp", "norm"] + sorted(x for x in rows if x.startswith("layer")):
        if k in rows:
            md.append(f"| {k} | " + " | ".join(f"{rows[k][kk]:+.4f}" for kk in kinds) + " |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
