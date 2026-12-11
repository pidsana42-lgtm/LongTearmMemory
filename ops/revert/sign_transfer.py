#!/usr/bin/env python3
"""Can sign(Δ) be predicted from θ_it alone, with statistics learned on a
smaller sibling pair whose base is public?  (closed form: counting tables)

Δ = θ_it − θ_base.  Features per weight element, all from θ_it:
  sign(w), |w| quartile within its tensor, sign of its row mean, sign of its
  column mean, role (q/k/v/o/gate/up/down/embed/norm/bias), depth quarter.
Fit P(sign Δ = + | feature) by counting on the SOURCE pair, apply to the
TARGET pair (base read only to score).  Reported:
  sign accuracy (hard prediction) on target, and on held-out source elements
  energy captured: per tensor the soft prediction s = 2p − 1 with the
  oracle-optimal scale  α* = <s, Δ>/‖s‖²  -> share of ‖Δ‖² removed.
  This is an UPPER BOUND for any magnitude rule given these signs; if it is
  ~0, sign priors are closed as a route.
Reference lines: identity (0% removed), true 1-bit Δ (sign of Δ itself + one
scale per tensor), computed on the same sample.

  python ops/revert/sign_transfer.py --src qwen25_05 --tgt qwen25_15
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

PAIRS = {
    "qwen25_05": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"),
    "qwen25_15": ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    "qwen25_3": ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"),
}
ROLES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
         "embed", "norm", "bias"]


def handles(repo):
    d = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"], local_files_only=True)
    h = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors") and not f.startswith("._"):
            fh = safe_open(os.path.join(d, f), framework="pt")
            for k in fh.keys():
                h[k] = (fh, k)
    return h


def role_of(k):
    if k.endswith(".bias"):
        return "bias"
    if "embed" in k:
        return "embed"
    if "norm" in k:
        return "norm"
    for r in ROLES[:7]:
        if r in k:
            return r
    return None


def feats(w: torch.Tensor, idx: torch.Tensor, role: str, dq: int) -> torch.Tensor:
    """Integer feature code for sampled flat indices of tensor w."""
    flat = w.reshape(-1)
    x = flat[idx]
    sw = (x > 0).long()
    q = torch.quantile(flat.abs()[:: max(1, flat.numel() // 500_000)].float(),
                       torch.tensor([0.25, 0.5, 0.75]))
    mb = torch.bucketize(x.abs(), q)
    if w.ndim == 2:
        r, c = idx // w.shape[1], idx % w.shape[1]
        rs = (w.mean(1)[r] > 0).long()
        cs = (w.mean(0)[c] > 0).long()
    else:
        rs = torch.zeros_like(sw)
        cs = torch.zeros_like(sw)
    ro = ROLES.index(role)
    return (((((sw * 4 + mb) * 2 + rs) * 2 + cs) * len(ROLES) + ro) * 4 + dq)


NF = 2 * 4 * 2 * 2 * len(ROLES) * 4


def sample_pair(pair, n_per, seed):
    base, it = PAIRS[pair]
    hb, hi = handles(base), handles(it)
    nl = 1 + max(int(m.group(1)) for k in hi for m in [re.search(r"layers\.(\d+)\.", k)] if m)
    g = torch.Generator().manual_seed(seed)
    out = []
    for k in sorted(hi):
        role = role_of(k)
        if role is None or k not in hb or "lm_head" in k:
            continue
        wi = hi[k][0].get_tensor(k).float()
        wb = hb[k][0].get_tensor(k).float()
        if wi.shape != wb.shape:
            continue
        m = re.search(r"layers\.(\d+)\.", k)
        dq = min(3, int(4 * int(m.group(1)) / nl)) if m else 0
        n = wi.numel()
        idx = torch.randint(0, n, (min(n_per, n),), generator=g)
        d = (wi - wb).reshape(-1)[idx]
        out.append({"key": k, "role": role, "f": feats(wi, idx, role, dq), "d": d,
                    "n": n, "dd_full": float((wi - wb).pow(2).sum())})
    return out


def table(samples, mask_fn=None):
    pos = torch.zeros(NF)
    tot = torch.zeros(NF)
    for i, s in enumerate(samples):
        sel = torch.ones_like(s["d"], dtype=torch.bool) if mask_fn is None else mask_fn(i, s)
        f, d = s["f"][sel], s["d"][sel]
        nz = d != 0
        tot.index_add_(0, f[nz], torch.ones(int(nz.sum())))
        pos.index_add_(0, f[nz], (d[nz] > 0).float())
    p = (pos + 1) / (tot + 2)          # Laplace
    return p


def score(samples, p, mask_fn=None):
    acc_n = acc_d = 0.0
    rem = tot = one = 0.0
    by_role = {}
    for i, s in enumerate(samples):
        sel = torch.ones_like(s["d"], dtype=torch.bool) if mask_fn is None else mask_fn(i, s)
        d, f = s["d"][sel], s["f"][sel]
        if d.numel() == 0:
            continue
        pr = p[f]
        hard = (pr > 0.5).float() * 2 - 1
        nz = d != 0
        acc_n += float((hard[nz] == torch.sign(d[nz])).sum())
        acc_d += float(nz.sum())
        soft = 2 * pr - 1
        # share of ‖Δ_t‖² removable with the best scalar on this prediction,
        # scaled from the sample to the full tensor energy
        dd = float((d * d).sum())
        frac = float((soft * d).sum()) ** 2 / (float((soft * soft).sum()) * dd) if dd > 0 else 0.0
        frac1 = float(d.abs().sum()) ** 2 / (d.numel() * dd) if dd > 0 else 0.0   # true 1-bit
        rem += frac * s["dd_full"]
        one += frac1 * s["dd_full"]
        tot += s["dd_full"]
        r = by_role.setdefault(s["role"], [0.0, 0.0])
        r[0] += float((hard[nz] == torch.sign(d[nz])).sum())
        r[1] += float(nz.sum())
    return {"sign_acc": acc_n / acc_d, "energy_removed": rem / tot, "true_1bit_removed": one / tot,
            "by_role": {k: v[0] / v[1] for k, v in by_role.items() if v[1]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="qwen25_05")
    ap.add_argument("--tgt", default="qwen25_15")
    ap.add_argument("--n-per", type=int, default=200_000)
    ap.add_argument("--out", default="ops/revert/out/sign_transfer")
    args = ap.parse_args()

    S = sample_pair(args.src, args.n_per, 0)
    T = sample_pair(args.tgt, args.n_per, 1)
    half = lambda i, s: torch.arange(s["d"].numel()) % 2 == 0  # noqa: E731
    other = lambda i, s: torch.arange(s["d"].numel()) % 2 == 1  # noqa: E731
    p_src = table(S, half)
    within = score(S, p_src, other)                 # same pair, held-out elements
    cross = score(T, table(S))                      # fit on source, apply to target
    p_tgt = table(T, half)
    tgt_within = score(T, p_tgt, other)             # target's own ceiling (needs base!)
    # a trivial baseline: predict sign(Δ) = −sign(w)  (weight-decay direction)
    triv = torch.zeros(NF)
    for code in range(NF):
        sw = code // (4 * 2 * 2 * len(ROLES) * 4)
        triv[code] = 0.0 if sw == 1 else 1.0
    trivial = score(T, triv * 0.02 + 0.49)          # soft p = 0.49/0.51
    res = {"src": args.src, "tgt": args.tgt, "within_src": within, "cross": cross,
           "within_tgt_ceiling": tgt_within, "trivial_minus_sign_w": trivial}
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    L = [f"# Sign prior transfer: fit on `{args.src}`, apply to `{args.tgt}` (base only scores)", "",
         "| setting | sign accuracy | share of ‖Δ‖² removed (oracle scale) | uses target base? |",
         "|---|---:|---:|---|",
         f"| trivial: sign Δ = −sign w | {100*trivial['sign_acc']:.2f}% | {100*trivial['energy_removed']:.3f}% | no |",
         f"| **cross-size table ({args.src} → {args.tgt})** | **{100*cross['sign_acc']:.2f}%** | "
         f"**{100*cross['energy_removed']:.3f}%** | **no** |",
         f"| within {args.src} (held-out elements) | {100*within['sign_acc']:.2f}% | {100*within['energy_removed']:.3f}% | — |",
         f"| within {args.tgt} (ceiling, fit on target) | {100*tgt_within['sign_acc']:.2f}% | {100*tgt_within['energy_removed']:.3f}% | yes |",
         f"| true 1-bit Δ (reference) | 100% | {100*cross['true_1bit_removed']:.2f}% | yes |",
         "", "Cross-size sign accuracy by role: " +
         ", ".join(f"{k} {100*v:.1f}%" for k, v in sorted(cross["by_role"].items()))]
    open(args.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
