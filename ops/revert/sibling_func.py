#!/usr/bin/env python3
"""Function-space orthogonal apex (base-free; hidden base read only to score at the end).

The plain apex uses the Frobenius inner product <θ_i, θ_j>.  Perplexity depends on layer outputs,
so here each linear weight uses the activation metric
    <W_i, W_j>_Σ = tr(W_i Σ W_jᵀ),   Σ = E[x xᵀ] of that layer's input,
with Σ measured on generic text by the coordinate-wise MEDIAN of the children (no base).
The tied embedding uses the metric of its two roles: output head (Σ of the final hidden state)
plus input lookup (token frequency).  Norms and biases keep the Frobenius metric.

  python ops/revert/sibling_func.py --base Qwen/Qwen2.5-0.5B --it Qwen/Qwen2.5-0.5B-Instruct \
      --children children_heavy12.txt --save-dir out/sibfunc_est --out out/sibfunc
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sibling_plus import get, handles  # noqa: E402
from sibling_rows import apex_batch  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="ORACLE, scoring only")
    ap.add_argument("--it", required=True, help="architecture + tokenizer only")
    ap.add_argument("--children", required=True)
    ap.add_argument("--n-calib", type=int, default=64)
    ap.add_argument("--maxlen", type=int, default=256)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repos = [r.strip() for r in open(a.children) if r.strip()]
    H = [handles(r) for r in repos]
    K = len(H)
    keys = sorted(k for k in H[0] if k != "lm_head.weight")

    # 1) median estimate (base-free) loaded into the instruct architecture
    tok = AutoTokenizer.from_pretrained(a.it)
    model = AutoModelForCausalLM.from_pretrained(a.it, dtype=torch.float32).to(dev).eval()
    own = {(n[len("model."):] if n.startswith("model.") else n): p for n, p in model.named_parameters()}
    med = {}
    for k in keys:
        if k == "embed_tokens.weight":
            R = own[k].shape[0]
            for s0 in range(0, R, 8192):
                Xc = torch.stack([get(h, k, s0, s0 + 8192).to(dev, torch.float32) for h in H])
                own[k][s0:s0 + Xc.shape[1]].copy_(Xc.median(0).values)
            continue
        X = torch.stack([get(h, k).to(dev, torch.float32) for h in H])
        med[k] = X.median(0).values
        own[k].copy_(med[k])
    print("median loaded", flush=True)

    # 2) activation second moments on generic text
    texts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wikitext2_sel_test.json")))["validation"]
    sig, cnt = {}, {}
    hooks = []
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            key = (n[len("model."):] if n.startswith("model.") else n) + ".weight"

            def hook(mod, inp, out, key=key):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                sig[key] = sig.get(key, 0) + x.T @ x
                cnt[key] = cnt.get(key, 0) + x.shape[0]
            hooks.append(m.register_forward_hook(hook))
    freq = torch.zeros(own["embed_tokens.weight"].shape[0], device=dev)
    for t in texts[: a.n_calib]:
        ids = tok(t, return_tensors="pt").input_ids[:, : a.maxlen].to(dev)
        freq += torch.bincount(ids[0], minlength=freq.numel()).float()
        model(ids)
    for h in hooks:
        h.remove()
    for k in sig:
        sig[k] = (sig[k] / cnt[k]).double()
    print("activation metrics:", len(sig), "linear inputs", flush=True)
    del model
    torch.cuda.empty_cache() if dev == "cuda" else None

    # 3) per-tensor apex in the chosen metric
    hb = handles(a.base)
    sq = {"median": 0.0, "apex_frob": 0.0, "apex_func": 0.0}
    BB = 0.0
    save = {}
    W = {}
    J = torch.eye(K, dtype=torch.float64, device=dev) - 1.0 / K
    f = (freq / freq.sum()).double() + 1e-6
    for n_, k in enumerate(keys):
        if k == "embed_tokens.weight":  # 136M params x 12: work in row chunks, fp32
            R = H[0][k][0].get_slice(H[0][k][1]).get_shape()[0]
            Gf = torch.zeros(K, K, dtype=torch.float64, device=dev)
            Gout, Gin = Gf.clone(), Gf.clone()
            So = sig.get("lm_head.weight")
            for s0 in range(0, R, 8192):
                Xc = torch.stack([get(h, k, s0, s0 + 8192).to(dev, torch.float32) for h in H])
                Gf += torch.einsum("ird,jrd->ij", Xc, Xc).double()
                if So is not None:
                    Gout += torch.einsum("ird,jrd->ij", Xc @ So.float(), Xc).double()
                Gin += torch.einsum("ird,r,jrd->ij", Xc, f[s0:s0 + Xc.shape[1]].float(), Xc).double()
            if So is None:
                Gout = Gf
            Gm = Gout / torch.trace(J @ Gout @ J) + Gin / torch.trace(J @ Gin @ J)
            wf = apex_batch(Gf[None])[0]
            wm = apex_batch(Gm[None])[0]
            parts = []
            for s0 in range(0, R, 8192):
                Xc = torch.stack([get(h, k, s0, s0 + 8192).to(dev, torch.float32) for h in H])
                bc = get(hb, k, s0, s0 + 8192).to(dev, torch.float32)  # scoring only
                BB += float((bc.double() ** 2).sum())
                sq["median"] += float(((Xc.median(0).values - bc).double() ** 2).sum())
                cf = torch.einsum("i,ird->rd", wf.float(), Xc)
                cm = torch.einsum("i,ird->rd", wm.float(), Xc)
                sq["apex_frob"] += float(((cf - bc).double() ** 2).sum())
                sq["apex_func"] += float(((cm - bc).double() ** 2).sum())
                parts.append(cm.to(torch.bfloat16).cpu())
            save[k] = torch.cat(parts).contiguous()
            W[k] = wm.tolist()
            continue
        X = torch.stack([get(h, k).to(dev, torch.float64) for h in H])
        Gf = torch.einsum("i...,j...->ij", X, X)
        Gm = torch.einsum("iod,jod->ij", torch.einsum("ioc,cd->iod", X, sig[k]), X) if k in sig else Gf
        wf = apex_batch(Gf[None])[0]
        wm = apex_batch(Gm[None])[0]
        W[k] = wm.tolist()
        b = get(hb, k).to(dev, torch.float64)  # scoring only
        BB += float((b ** 2).sum())
        sq["median"] += float(((med[k].double() - b) ** 2).sum())
        for tag, w in (("apex_frob", wf), ("apex_func", wm)):
            c = torch.einsum("i,i...->...", w, X)
            sq[tag] += float(((c - b) ** 2).sum())
            if tag == "apex_func":
                save[k] = c.to(torch.bfloat16).cpu().contiguous()
        if (n_ + 1) % 60 == 0:
            print(f"  [{n_+1}/{len(keys)}]", flush=True)
    rel = {t: math.sqrt(v / BB) for t, v in sq.items()}
    os.makedirs(a.save_dir, exist_ok=True)
    save_file(save, os.path.join(a.save_dir, "model.safetensors"))
    json.dump({"rel": rel, "w": W, "children": repos}, open(a.out + ".json", "w"))
    L = ["# Function-space apex (heavy-12)", "", "| estimator | rel. weight error | reads base? |", "|---|---:|---|"]
    for t, v in rel.items():
        L.append(f"| {t} | {100*v:.3f}% | no |")
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
