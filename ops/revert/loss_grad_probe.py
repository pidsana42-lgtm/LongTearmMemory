#!/usr/bin/env python3
"""Cheap diagnostic: do loss *gradients* at θ_it point back to the base?

Base-free idea: θ_base should be (near) stationary for the pretraining loss,
∇L_pt(θ_base) ≈ 0, while θ_it is not; and Δ = θ_it − θ_base was produced by
descending the chat loss.  Before any training, measure (oracle Δ, scoring only):

  cos(−∇L_pt(θ_it), −Δ)      does one pretraining-loss step move toward base?
  cos(+∇L_chat(θ_it), −Δ)    does ascending the chat loss move toward base?
  best single step error     ‖θ_it − α* g − θ_base‖ / ‖θ_base‖ at the oracle α*
  subspace capture           share of ‖Δ‖² inside span{per-batch gradients}

Proxy data only (no training data of either model): raw prose for L_pt, the
instruct model's own greedy answers to neutral prompts for L_chat.

  python ops/revert/loss_grad_probe.py --base Qwen/Qwen2.5-0.5B \
      --it Qwen/Qwen2.5-0.5B-Instruct --out ops/revert/out/loss_grad_qwen25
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


def flat_grad(model) -> torch.Tensor:
    return torch.cat([p.grad.detach().float().reshape(-1).cpu() for p in model.parameters()])


def flat_params(model) -> torch.Tensor:
    return torch.cat([p.detach().float().reshape(-1).cpu() for p in model.parameters()])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="ORACLE, scoring only")
    ap.add_argument("--it", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=256)
    args = ap.parse_args()

    dev = A.MPS
    tok, it = A.load(args.it, dtype=torch.float32)
    _, base = A.load(args.base, dtype=torch.float32)
    th_it, th_b = flat_params(it), flat_params(base)
    del base
    negD = th_b - th_it                                 # direction back to base
    nD, nB = float(negD.norm()), float(th_b.norm())
    print(f"‖Δ‖/‖θ_base‖ = {100*nD/nB:.3f}%", flush=True)

    # ---- proxy batches
    prose = list(A.PROSE if isinstance(A.PROSE, (list, tuple)) else [A.PROSE]) + list(A.PPL_TEXTS)
    pt_batches = [tok(t, return_tensors="pt", truncation=True, max_length=args.max_len).input_ids
                  for t in prose]
    chat_batches = []
    it.eval()
    for q in A.NEUTRAL_Q[:12]:
        ids = A.chat_ids(tok, q).to(dev)
        with torch.no_grad():
            out = it.generate(ids, max_new_tokens=64, do_sample=False,
                              pad_token_id=tok.pad_token_id)
        chat_batches.append((out.cpu(), ids.shape[1]))     # loss on answer tokens only

    def grad_of(ids, start=0):
        it.zero_grad(set_to_none=False)
        ids = ids.to(dev)
        labels = ids.clone()
        labels[:, :start] = -100
        loss = it(ids, labels=labels).loss
        loss.backward()
        return flat_grad(it), float(loss)

    res = {"rel_delta": nD / nB}

    def dot(a, b, chunk=1 << 24):
        acc = 0.0
        for i in range(0, a.numel(), chunk):
            acc += float((a[i:i + chunk].double() * b[i:i + chunk].double()).sum())
        return acc

    for name, batches in (("pt", [(b, 0) for b in pt_batches]), ("chat", chat_batches)):
        store, losses = [], []                       # fp16 copies, Gram built incrementally
        k = len(batches)
        G = torch.zeros(k, k, dtype=torch.float64)
        bvec = torch.zeros(k, dtype=torch.float64)    # <g_i, −Δ>
        gsum = torch.zeros_like(negD)
        for i, (ids, st) in enumerate(batches):
            g, l = grad_of(ids, st)
            losses.append(l)
            gsum += g
            bvec[i] = dot(g, negD)
            G[i, i] = dot(g, g)
            for j, h in enumerate(store):
                G[i, j] = G[j, i] = dot(g, h.float())
            store.append(g.half())
            del g
        del store
        step = -gsum if name == "pt" else gsum
        sd, ss = dot(step, negD), dot(step, step)
        cos = sd / (math.sqrt(ss) * nD)
        a = sd / ss
        best = math.sqrt(max(nD**2 - sd**2 / ss, 0)) / nB
        coef = torch.linalg.lstsq(G, bvec[:, None]).solution[:, 0]
        cap = float(bvec @ coef) / nD**2              # ‖proj_span(−Δ)‖² / ‖Δ‖²
        res[name] = {"mean_loss": sum(losses) / len(losses), "cos_step_to_base": cos,
                     "alpha_star": a, "best_single_step_rel": best,
                     "span_capture": cap, "k": k}
        print(f"{name:5s} loss {res[name]['mean_loss']:.3f}  cos(step, −Δ) {cos:+.4f}  "
              f"best step -> {100*best:.3f}% (identity {100*nD/nB:.3f}%)  "
              f"span{k} captures {100*cap:.3f}% of ‖Δ‖²", flush=True)
        del gsum
    json.dump(res, open(args.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
