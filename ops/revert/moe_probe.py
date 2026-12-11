#!/usr/bin/env python3
"""Do some MoE experts survive post-training untouched (base leak)? Weight-only, HTTP range reads, CPU.

For each sampled layer and expert e (gate/up/down concatenated) of a public base/instruct MoE pair:
  rel   = ||W_post - W_base|| / ||W_base||
  ident = fraction of bit-identical elements
  scale = <W_post, W_base> / <W_base, W_base>  (pure weight decay would give scale < 1 with ~0 residual)
  res   = ||W_post - scale * W_base|| / ||W_base||
Non-expert tensors of the same layers (attention, router, shared expert) are reported for reference.
The base is read only to score; this probe asks whether a leak exists at all.

  python moe_probe.py --base allenai/OLMoE-1B-7B-0924 --post allenai/OLMoE-1B-7B-0924-Instruct --out out/moe_olmoe
"""
import argparse
import json
import re
from collections import defaultdict

import numpy as np

from heldout_build import fs, headers, norm


def retry(fn, *a, tries=6):
    import time
    for t in range(tries):
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001  (network drops, timeouts)
            if t == tries - 1:
                raise
            print("retry", type(e).__name__, flush=True)
            time.sleep(30 * (t + 1))

EXP = re.compile(r"^layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(\w+)\.weight$")
LAY = re.compile(r"^layers\.(\d+)\.")


def index(repo):
    out = {}
    for f, n, hdr in headers(repo):
        for k, m in hdr.items():
            if k != "__metadata__":
                out[norm(k)] = (f, n, m)
    return out


def get(repo, ent):
    f, n, m = ent
    s, e = m["data_offsets"]
    with fs.open(f"{repo}/{f}", "rb", block_size=1 << 22) as fh:
        fh.seek(8 + n + s)
        raw = fh.read(e - s)
    if m["dtype"] == "BF16":
        return np.frombuffer(raw, np.uint16).copy(), (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    dt = {"F16": np.float16, "F32": np.float32}[m["dtype"]]
    a = np.frombuffer(raw, dt)
    return a.view(np.uint16 if dt == np.float16 else np.uint32).copy(), a.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--layers", default="first,mid,last")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ib, ip = index(a.base), index(a.post)
    nl = 1 + max(int(LAY.match(k).group(1)) for k in ib if LAY.match(k))
    pick = {"first": 0, "mid": nl // 2, "last": nl - 1}
    layers = sorted({pick.get(x, None) if x in pick else int(x) for x in a.layers.split(",")})
    print(f"{a.base}: {nl} layers, probing {layers}", flush=True)
    acc = defaultdict(lambda: np.zeros(5))  # (layer, expert|name) -> [dd, bb, pb, pp, ident, n] accumulators
    cnt = defaultdict(lambda: [0, 0])
    for k in sorted(ib):
        m = LAY.match(k)
        if not m or int(m.group(1)) not in layers or not k.endswith("weight") or k not in ip:
            continue
        if ib[k][2]["shape"] != ip[k][2]["shape"] or len(ib[k][2]["shape"]) != 2:
            continue
        em = EXP.match(k)
        key = (int(m.group(1)), f"expert {int(em.group(2)):03d}") if em else (int(m.group(1)), re.sub(r"^layers\.\d+\.", "", k))
        rb, b = retry(get, a.base, ib[k])
        rp, p = retry(get, a.post, ip[k])
        b, p = b.astype(np.float64), p.astype(np.float64)
        assert np.isfinite(b).all() and np.isfinite(p).all(), k
        d = p - b
        acc[key] += np.array([d @ d, b @ b, p @ b, p @ p, 0.0])
        cnt[key][0] += int((rb == rp).sum())
        cnt[key][1] += b.size
    rows = []
    for (l, name), (dd, bb, pb, pp, _) in sorted(acc.items()):
        s = pb / bb
        res = np.sqrt(max(pp - 2 * s * pb + s * s * bb, 0.0) / bb)
        rows.append({"layer": l, "name": name, "rel": float(np.sqrt(dd / bb)), "ident": cnt[(l, name)][0] / cnt[(l, name)][1],
                     "scale": float(s), "res": float(res), "expert": name.startswith("expert")})
    json.dump({"base": a.base, "post": a.post, "layers": layers, "rows": rows}, open(a.out + ".json", "w"), indent=1)
    L = [f"# MoE expert probe: `{a.base}` -> `{a.post}`", ""]
    for l in layers:
        ex = [r for r in rows if r["layer"] == l and r["expert"]]
        ne = [r for r in rows if r["layer"] == l and not r["expert"]]
        if not ex:
            continue
        rel = np.array([r["rel"] for r in ex])
        L += [f"## layer {l}: {len(ex)} experts", "",
              f"expert rel‖Δ‖: min {100*rel.min():.3f}%, p10 {100*np.percentile(rel,10):.3f}%, median {100*np.median(rel):.3f}%, "
              f"max {100*rel.max():.3f}%; max bit-identical fraction {max(r['ident'] for r in ex):.3f}", "",
              "| tensor | rel ‖Δ‖ | bit-identical | fitted scale | residual after scale |", "|---|---:|---:|---:|---:|"]
        for r in sorted(ex, key=lambda r: r["rel"])[:5] + sorted(ex, key=lambda r: r["rel"])[-2:] + ne:
            L.append(f"| {r['name']} | {100*r['rel']:.3f}% | {r['ident']:.3f} | {r['scale']:.5f} | {100*r['res']:.3f}% |")
        L.append("")
    open(a.out + ".md", "w").write("\n".join(L))
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
