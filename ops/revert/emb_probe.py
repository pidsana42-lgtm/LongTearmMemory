#!/usr/bin/env python3
"""Do rarely-used embedding rows survive post-training in UNTIED models? Weight-only, HTTP range reads, CPU (2026-12-11).

In a tied model the lm_head softmax gradient touches every row (grad_probe found no surviving rows in Qwen2.5-0.5B).
With untied input embeddings, a token that never appears in the post-training data gets zero gradient, so under
AdamW its row changes only by decoupled weight decay: row_post = c * row_base, with c the same for all such rows
(bit-identical if weight decay was 0 on embeddings).

Per row: rel = |post - base| / |base|, bit-identical, scale = <post,base>/<base,base>, residual after that scale.
Rows are binned by their count in a raw WikiText-103 sample (tokenized with the base tokenizer).
Base-free side question: rows bit-identical between two RELEASES of the same base. If such rows also equal the
base, sibling agreement would recover them without the base. The base is read only to score.

  python emb_probe.py --base allenai/OLMoE-1B-7B-0924 --post allenai/OLMoE-1B-7B-0924-Instruct allenai/OLMoE-1B-7B-0924-SFT --out out/emb_olmoe
"""
import argparse
import json

import numpy as np

from heldout_build import fs, headers, norm

TENS = ("embed_tokens.weight", "lm_head.weight")


def retry(fn, *a, tries=6):
    import time
    for t in range(tries):
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001
            if t == tries - 1:
                raise
            print("retry", type(e).__name__, flush=True)
            time.sleep(30 * (t + 1))


def load(repo, key):
    for f, n, hdr in retry(headers, repo):
        for k, m in hdr.items():
            if norm(k) != key:
                continue
            s, e = m["data_offsets"]

            def rd():
                with fs.open(f"{repo}/{f}", "rb", block_size=1 << 24) as fh:
                    fh.seek(8 + n + s)
                    return fh.read(e - s)
            raw = retry(rd)
            dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[m["dtype"]]
            return np.frombuffer(raw, dt).reshape(m["shape"]), m["dtype"]
    return None, None


def f32(x, dtype):
    if dtype == "BF16":
        return (x.astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float32)


def rowstats(B, P, dt_b, dt_p, CH=4096):
    rel, ident, scale, res = [], [], [], []
    for i in range(0, B.shape[0], CH):
        b, p = f32(B[i:i + CH], dt_b).astype(np.float64), f32(P[i:i + CH], dt_p).astype(np.float64)
        nb2 = np.maximum((b * b).sum(1), 1e-30)
        d = p - b
        rel.append(np.sqrt((d * d).sum(1) / nb2))
        ident.append((B[i:i + CH] == P[i:i + CH]).all(1) if dt_b == dt_p else (b == p).all(1))
        s = (p * b).sum(1) / nb2
        scale.append(s)
        r = p - s[:, None] * b
        res.append(np.sqrt((r * r).sum(1) / nb2))
    return np.concatenate(rel), np.concatenate(ident), np.concatenate(scale), np.concatenate(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--post", nargs="+", required=True)
    ap.add_argument("--ntok", type=int, default=2_000_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    paras = [t for t in ds.select(range(40000))["text"] if len(t) > 200]
    ids = []
    for i in range(0, len(paras), 500):
        ids += tok("\n".join(paras[i:i + 500])).input_ids
        if len(ids) >= a.ntok:
            break
    ids = np.array(ids[:a.ntok])
    print("sample tokens", len(ids), flush=True)

    res = {"base": a.base, "post": a.post, "tensors": {}}
    md = [f"# Embedding-row probe (untied): `{a.base}`", ""]
    for key in TENS:
        B, dtb = load(a.base, key)
        if B is None:
            md.append(f"`{key}`: not in base (tied)")
            continue
        V = B.shape[0]
        cnt = np.bincount(ids, minlength=V)[:V]
        nv = len(tok)
        bins = {"padding (id >= len(tokenizer))": np.arange(V) >= nv}
        real = np.arange(V) < nv
        for lo, hi, lab in ((0, 0, "count 0"), (1, 9, "count 1-9"), (10, 999, "count 10-999"), (1000, 10**12, "count >= 1000")):
            bins[lab] = real & (cnt >= lo) & (cnt <= hi)
        posts = {}
        for repo in a.post:
            P, dtp = load(repo, key)
            if P is None or P.shape != B.shape:
                md.append(f"`{key}` {repo}: missing or shape {None if P is None else P.shape} vs {B.shape}")
                continue
            posts[repo] = (P, dtp)
            rel, ident, scale, rs = rowstats(B, P, dtb, dtp)
            tab = {}
            for lab, m in bins.items():
                if m.sum() == 0:
                    continue
                tab[lab] = {"rows": int(m.sum()), "rel_median": float(np.median(rel[m])), "rel_min": float(rel[m].min()),
                            "frac_bit_identical": float(ident[m].mean()), "scale_median": float(np.median(scale[m])),
                            "scale_iqr": float(np.percentile(scale[m], 75) - np.percentile(scale[m], 25)),
                            "res_median": float(np.median(rs[m])), "frac_res_below_1e-3": float((rs[m] < 1e-3).mean())}
            res["tensors"][f"{key} | {repo}"] = tab
            md += [f"## `{key}`: `{repo}`", "",
                   "| token bin | rows | rel ‖Δ‖ median | min | bit-identical | median scale | scale IQR | residual median | residual < 0.1% |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for lab, e in tab.items():
                md.append(f"| {lab} | {e['rows']} | {100*e['rel_median']:.3f}% | {100*e['rel_min']:.4f}% | {e['frac_bit_identical']:.3f} | "
                          f"{e['scale_median']:.5f} | {e['scale_iqr']:.1e} | {100*e['res_median']:.4f}% | {e['frac_res_below_1e-3']:.3f} |")
            md.append("")
        # sibling agreement: rows identical across two releases, and whether those rows equal the base
        names = list(posts)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                (P1, d1), (P2, d2) = posts[names[i]], posts[names[j]]
                same = (P1 == P2).all(1) if d1 == d2 else np.zeros(V, bool)
                eqb = same & ((P1 == B).all(1) if d1 == dtb else False)
                k = f"{key} | {names[i]} == {names[j]}"
                res["tensors"][k] = {"rows_identical": int(same.sum()), "of_which_equal_base": int(np.sum(eqb))}
                md.append(f"- `{key}` rows bit-identical between `{names[i]}` and `{names[j]}`: {int(same.sum())} / {V}, "
                          f"of which equal to base: {int(np.sum(eqb))}")
        md.append("")
        del B, posts
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
