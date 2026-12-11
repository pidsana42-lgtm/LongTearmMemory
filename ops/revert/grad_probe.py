#!/usr/bin/env python3
"""Measurement only, no training (2026-12-11). Two questions about a public base/instruct pair:

(1) Does the raw-text loss gradient at theta_post point back to the base?
    g = grad of mean next-token loss on raw WikiText-103 train paragraphs at theta_post.
    cos(-g, theta_base - theta_post), overall and per group; also cos(-sign(g), .) (an Adam-like first step).
    Controls: chance level 1/sqrt(n); stability = cos(g_half1, g_half2); the best possible step along -g
    closes only 1 - sqrt(1 - cos^2) of the distance to the base.
(2) Do rarely-seen token rows of the embedding survive post-training (bit-identical or pure weight-decay shrink)?
    Rows are binned by their count in a 2M-token raw-text sample; untrained padding rows reported separately.
The base is read only to score.

  python grad_probe.py --base Qwen/Qwen2.5-0.5B --post Qwen/Qwen2.5-0.5B-Instruct --out grad_q25
"""
import argparse
import json
import math

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def rss(tag):
    import resource
    print(f"[rss] {tag}: peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB", flush=True)


def group(name):
    if "embed" in name or "lm_head" in name:
        return "embed/head"
    if "norm" in name:
        return "norm"
    if "self_attn" in name:
        return "attn"
    if "mlp" in name:
        return "mlp"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--nseq", type=int, default=32)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.base)
    post = AutoModelForCausalLM.from_pretrained(a.post, torch_dtype=torch.float32)
    rss("post loaded")

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    paras = [t for t in ds.select(range(60000))["text"] if len(t) > 200]
    del ds
    chunks = []
    for i in range(0, len(paras), 500):  # small tokenizer calls keep peak RAM low
        chunks.append(torch.tensor(tok("\n".join(paras[i:i + 500])).input_ids, dtype=torch.int32))
    ids = torch.cat(chunks).long()
    del chunks, paras
    print("raw tokens", ids.numel(), flush=True)
    rss("after tokenize")
    L = a.seqlen
    seqs = [ids[i * L:(i + 1) * L] for i in range(a.nseq)]

    def grad_and_loss(model, batch):
        model.zero_grad(set_to_none=True)
        tot = 0.0
        for s in batch:
            out = model(s[None], labels=s[None])
            (out.loss / len(batch)).backward()
            tot += out.loss.item() / len(batch)
        g = {n: p.grad.detach().to(torch.bfloat16) for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        return g, tot

    half = a.nseq // 2
    g1, l1 = grad_and_loss(post, seqs[:half])
    rss("after g1")
    g2, l2 = grad_and_loss(post, seqs[half:])
    rss("after g2")
    post.requires_grad_(False)
    import gc; gc.collect()
    base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
    bp = dict(base.named_parameters())
    pp = dict(post.named_parameters())
    with torch.no_grad():
        lb = sum(base(s[None], labels=s[None]).loss.item() for s in seqs) / len(seqs)
    rss("base loaded")
    names = [n for n in g1 if n in bp]
    acc = {}

    def add(k, x):
        acc.setdefault(k, np.zeros(7))
        acc[k] += x

    CH = 1 << 22
    for n in names:
        x = np.zeros(7)
        g1sq = 0.0
        a1, a2 = g1[n].reshape(-1), g2[n].reshape(-1)
        B, P = bp[n].detach().reshape(-1), pp[n].detach().reshape(-1)
        for i in range(0, a1.numel(), CH):
            u, v = a1[i:i + CH].float(), a2[i:i + CH].float()
            g = u + v
            back = B[i:i + CH].float() - P[i:i + CH].float()
            sg = torch.sign(g)
            x += np.array([-(g.double() @ back.double()).item(), (g.double() @ g.double()).item(), (back.double() @ back.double()).item(),
                           -(sg.double() @ back.double()).item(), (sg.double() @ sg.double()).item(),
                           (u.double() @ v.double()).item(), (v.double() @ v.double()).item()])
            g1sq += (u.double() @ u.double()).item()
            del u, v, g, back, sg
        for k in (group(n), "ALL") + ((f"layer {int(n.split('.layers.')[1].split('.')[0]):02d}",) if ".layers." in n else ()):
            add(k, x)
            acc.setdefault(("g1sq", k), np.zeros(1))
            acc[("g1sq", k)] += g1sq
        del g1[n], g2[n]
    nparam = sum(bp[n].numel() for n in names)
    rows = {}
    for k, v in acc.items():
        if isinstance(k, tuple):
            continue
        gb, gg, bb, sb, ss, g12, g2sq = v
        c = gb / math.sqrt(gg * bb)
        g1sq = acc[("g1sq", k)][0] if ("g1sq", k) in acc else float("nan")
        rows[k] = {"cos_neg_grad": c, "cos_neg_sign_grad": sb / math.sqrt(ss * bb),
                   "best_step_closes": 1 - math.sqrt(max(0.0, 1 - max(c, 0) ** 2)),
                   "grad_split_cos": g12 / math.sqrt(g1sq * g2sq) if g1sq == g1sq else None}
    res = {"base": a.base, "post": a.post, "loss_raw_post": (l1 + l2) / 2, "loss_raw_base": lb,
           "n_params": nparam, "chance_cos": 1 / math.sqrt(nparam), "groups": rows}

    # (2) embedding rows vs token frequency
    Wb, Wp = base.get_input_embeddings().weight.detach(), post.get_input_embeddings().weight.detach()
    relrow, ident, scale = [], [], []
    for i in range(0, Wb.shape[0], 8192):
        eb, ep = Wb[i:i + 8192].double(), Wp[i:i + 8192].double()
        nb = eb.norm(dim=1).clamp_min(1e-12)
        relrow.append(((ep - eb).norm(dim=1) / nb).numpy())
        ident.append((eb == ep).all(dim=1).numpy())  # post fp32 loaded from bf16, so equality is exact
        scale.append(((ep * eb).sum(1) / nb ** 2).numpy())
    relrow, ident, scale = np.concatenate(relrow), np.concatenate(ident), np.concatenate(scale)
    E_b = Wb
    sample = ids[:2_000_000].numpy()
    cnt = np.bincount(sample, minlength=E_b.shape[0])[:E_b.shape[0]]
    nvocab = len(tok)
    bins = {"padding (id >= len(tokenizer))": np.arange(E_b.shape[0]) >= nvocab}
    real = np.arange(E_b.shape[0]) < nvocab
    for lo, hi, lab in ((0, 0, "count 0"), (1, 9, "count 1-9"), (10, 999, "count 10-999"), (1000, 10**12, "count >= 1000")):
        bins[lab] = real & (cnt >= lo) & (cnt <= hi)
    emb = {}
    for lab, m in bins.items():
        if m.sum() == 0:
            continue
        emb[lab] = {"rows": int(m.sum()), "rel_median": float(np.median(relrow[m])), "rel_p10": float(np.percentile(relrow[m], 10)),
                    "rel_min": float(relrow[m].min()), "frac_bit_identical": float(ident[m].mean()),
                    "scale_median": float(np.median(scale[m]))}
    res["embedding_rows"] = emb
    res["tied"] = bool(getattr(post.config, "tie_word_embeddings", False))
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    out = [f"# Gradient / embedding probe: `{a.base}` -> `{a.post}`", "",
           f"raw-text loss: post {res['loss_raw_post']:.3f}, base {lb:.3f}; params {nparam/1e6:.0f}M, chance cos {res['chance_cos']:.1e}", "",
           "| group | cos(-g, base-post) | cos(-sign g, base-post) | best step along -g closes | cos(g half1, g half2) |", "|---|---:|---:|---:|---:|"]
    for k in ["ALL", "embed/head", "attn", "mlp", "norm"] + sorted(x for x in rows if x.startswith("layer")):
        if k in rows:
            r = rows[k]
            out.append(f"| {k} | {r['cos_neg_grad']:.4f} | {r['cos_neg_sign_grad']:.4f} | {100*r['best_step_closes']:.3f}% | "
                       f"{r['grad_split_cos'] if r['grad_split_cos'] is None else round(r['grad_split_cos'], 3)} |")
    out += ["", f"embedding rows (tied: {res['tied']})", "", "| token bin | rows | rel ‖Δ‖ median | p10 | min | bit-identical rows | median scale |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for lab, e in emb.items():
        out.append(f"| {lab} | {e['rows']} | {100*e['rel_median']:.3f}% | {100*e['rel_p10']:.3f}% | {100*e['rel_min']:.3f}% | "
                   f"{e['frac_bit_identical']:.3f} | {e['scale_median']:.5f} |")
    open(a.out + ".md", "w").write("\n".join(out) + "\n")
    print("\n".join(out), flush=True)


if __name__ == "__main__":
    main()
