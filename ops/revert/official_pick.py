#!/usr/bin/env python3
"""Pick a base candidate among a vendor's official variants, without the base.

Setting: the vendor releases several models built on one hidden base (instruct,
guard, embedding, reranker, ...).  Some are fine-tunes of the instruct model
(chains), some may start nearer the base.  The median gate in
sibling_restore.py fails here: when most variants sit on the instruct chain the
median is pulled to the instruct side and a near-base variant looks like the
outlier (Qwen3Guard-Gen-0.6B: 0.59% from base, dropped as "far").

Base-free rule
  1. Gram matrix of all variants over the tensors they share (embedding /
     lm_head excluded: vocab and heads differ between variants).
  2. Collapse chains: single-link clusters at  d_ij < chain x median(d).
  3. Clusters that contain a model declared post-trained (--post, e.g. the
     instruct release) are leaves, never the root.
  4. Root candidate = the variant farthest from the post-trained cluster(s);
     reported alongside the norm signature (post-training shrinks ‖θ‖ slightly:
     cos(Δ, θ_base) < 0 in every pair we measured, so larger ‖θ‖ = more base-like).

The base is read only to score: each variant's ‖θ_i − θ_base‖/‖θ_base‖.

  python ops/revert/official_pick.py --base Qwen/Qwen3-0.6B-Base \
      --post Qwen/Qwen3-0.6B --variants official_qwen3_06b.txt --out out/pick_qwen3_06b
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

SKIP = ("embed_tokens", "lm_head", "score.", "classifier")


def handles(repo: str) -> dict:
    d = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])
    h = {}
    for root, _, files in os.walk(d):
        for f in sorted(files):
            if f.endswith(".safetensors") and not f.startswith("._"):  # exFAT AppleDouble
                fh = safe_open(os.path.join(root, f), framework="pt")
                for k in fh.keys():
                    kk = k
                    for pre in ("language_model.model.", "language_model.", "model.", "base_model.model.", "transformer."):
                        if kk.startswith(pre):
                            kk = kk[len(pre):]
                    h.setdefault(kk, (fh, k))
    return h


def shape(h, k):
    fh, raw = h[k]
    return tuple(fh.get_slice(raw).get_shape())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="ORACLE, scoring only")
    ap.add_argument("--post", required=True, help="comma list of known post-trained releases")
    ap.add_argument("--variants", required=True, help="file: one repo per line (may include --post)")
    ap.add_argument("--chain", type=float, default=0.25)
    ap.add_argument("--min-cover", type=float, default=0.8,
                    help="drop a variant sharing < this fraction of the base's layer tensors")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    post = [p for p in args.post.split(",") if p]
    names = list(dict.fromkeys(post + [r.strip() for r in open(args.variants) if r.strip()]))
    hb = handles(args.base)
    bkeys = sorted(k for k in hb if not any(s in k for s in SKIP))
    H, used, notes = [], [], {}
    for r in names:
        try:
            h = handles(r)
        except Exception as e:
            notes[r] = f"load failed: {type(e).__name__}"
            continue
        ok = [k for k in bkeys if k in h and shape(h, k) == shape(hb, k)]
        cover = len(ok) / len(bkeys)
        if cover < args.min_cover:
            notes[r] = f"shares {100*cover:.0f}% of tensors"
            continue
        H.append(h)
        used.append(r)
        notes[r] = f"shares {100*cover:.0f}%"
    keys = [k for k in bkeys if all(k in h and shape(h, k) == shape(hb, k) for h in H)]
    K = len(H)
    print(f"{K} variants, {len(keys)}/{len(bkeys)} common tensors", flush=True)

    G = torch.zeros(K + 1, K + 1, dtype=torch.float64)
    for n, k in enumerate(keys):
        X = torch.stack([h[k][0].get_tensor(h[k][1]).double().reshape(-1) for h in H] +
                        [hb[k][0].get_tensor(hb[k][1]).double().reshape(-1)])
        G += X @ X.T
        if (n + 1) % 100 == 0:
            print(f"  [{n+1}/{len(keys)}]", flush=True)
    sq = G.diag()
    D = (sq[:, None] + sq[None, :] - 2 * G).clamp_min(0).sqrt()
    nb = math.sqrt(float(sq[K]))
    Dv = D[:K, :K]                         # base-free part
    off = Dv[~torch.eye(K, dtype=torch.bool)]
    thr = args.chain * float(off.median()) if K > 1 else 0.0

    # single-link chain clusters (base-free)
    lab = list(range(K))
    for i in range(K):
        for j in range(i + 1, K):
            if Dv[i, j] < thr:
                a, b = lab[i], lab[j]
                lab = [a if x == b else x for x in lab]
    post_cl = {lab[i] for i, n in enumerate(used) if n in post}
    cand = [i for i in range(K) if lab[i] not in post_cl]
    post_idx = [i for i in range(K) if lab[i] in post_cl]
    far = {i: float(min(Dv[i, j] for j in post_idx)) for i in range(K)} if post_idx else {}
    pick = max(cand, key=lambda i: far[i]) if cand and post_idx else None

    rows = []
    for i, n in enumerate(used):
        rows.append({"variant": n, "cluster": lab[i], "post_cluster": lab[i] in post_cl,
                     "norm": math.sqrt(float(sq[i])), "dist_to_post": far.get(i),
                     "oracle_rel_to_base": float(D[i, K]) / nb})
    norms_rank = sorted(range(K), key=lambda i: -float(sq[i]))
    # medoid rule (orthogonal-branch geometry): with branches leaving the base at
    # right angles, the variant nearest the base minimises the summed distance to
    # the other branches' tips.  One representative per chain cluster (its member
    # nearest the others), so a chain is not counted twice.
    reps = {}
    for i in range(K):
        reps.setdefault(lab[i], []).append(i)
    R = [min(m, key=lambda i: float(Dv[i].sum())) for m in reps.values()]
    medoid = min(R, key=lambda i: sum(float(Dv[i, j]) for j in R if j != i)) if len(R) > 1 else None
    # right-angle root test (the user's orthogonality idea, as a selection rule):
    # seen from the true root, two other variants are either on different
    # branches (angle 90°, cos 0) or on the same chain (angle 0°, cos 1); from any
    # other point the angles are oblique.  score(r) = max over pairs of
    # min(|cos|, |1 − cos|); the root candidate minimises it.  Base-free.
    import itertools
    ang = {}
    for c in range(K):
        oth = [i for i in range(K) if i != c]
        sc = []
        for i, j in itertools.combinations(oth, 2):
            a_, b_, d_ = float(Dv[c, i]), float(Dv[c, j]), float(Dv[i, j])
            if a_ > 0 and b_ > 0:
                cs = (a_ * a_ + b_ * b_ - d_ * d_) / (2 * a_ * b_)
                sc.append(min(abs(cs), abs(1 - cs)))
        ang[c] = (max(sc) if sc else float("nan"), sum(sc) / len(sc) if sc else float("nan"))
    ra = min(ang, key=lambda c: ang[c][0]) if K >= 3 else None
    # orthogonal apex over the representatives (Gram of variants only)
    apex = None
    if len(R) >= 3:
        import apex_restore as AR
        Gr = G[R][:, R]
        w, h2, _ = AR.solve(Gr)
        gb = G[R, K]
        e2 = float(w @ Gr @ w) - 2 * float(w @ gb) + float(sq[K])
        apex = {"weights": dict(zip([used[i] for i in R], map(float, w))),
                "oracle_rel": math.sqrt(max(e2, 0)) / nb,
                "pred_h_rel": math.sqrt(h2) / nb if h2 > 0 else None}
    res = {"base_oracle": args.base, "post": post, "notes": notes, "common_tensors": len(keys),
           "chain_threshold": thr, "variants": rows,
           "pick": used[pick] if pick is not None else None,
           "pick_oracle_rel": rows[pick]["oracle_rel_to_base"] if pick is not None else None,
           "best_oracle": min(rows, key=lambda r: r["oracle_rel_to_base"])["variant"] if rows else None,
           "largest_norm": used[norms_rank[0]] if K else None,
           "right_angle_pick": used[ra] if ra is not None else None,
           "right_angle_oracle_rel": rows[ra]["oracle_rel_to_base"] if ra is not None else None,
           "right_angle_scores": {used[c]: {"max": ang[c][0], "mean": ang[c][1]} for c in ang},
           "medoid_pick": used[medoid] if medoid is not None else None,
           "medoid_oracle_rel": rows[medoid]["oracle_rel_to_base"] if medoid is not None else None,
           "apex_over_reps": apex,
           "dist_matrix": {used[i]: {used[j]: float(Dv[i, j]) for j in range(K)} for i in range(K)},
           "post_oracle_rel": min((r["oracle_rel_to_base"] for r in rows if r["variant"] in post), default=None)}
    json.dump(res, open(args.out + ".json", "w"), indent=1)

    L = [f"# Base candidate among official variants (`{args.base}` hidden)", "",
         f"- {K} variants on {len(keys)} shared tensors; chain threshold {thr:.3f}",
         f"- **base-free pick: `{res['pick']}`** -> oracle rel. error **"
         + (f"{100*res['pick_oracle_rel']:.2f}%" if res['pick_oracle_rel'] is not None else "n/a")
         + "**" + (f" (known post-trained release: {100*res['post_oracle_rel']:.2f}%)" if res['post_oracle_rel'] else ""),
         f"- oracle best variant: `{res['best_oracle']}`; largest ‖θ‖ (norm signature): `{res['largest_norm']}`",
         f"- **right-angle root test (no base): `{res['right_angle_pick']}`** (score "
         + (f"{ang[ra][0]:.3f}" if ra is not None else "n/a") + ") -> oracle rel. error "
         + (f"**{100*res['right_angle_oracle_rel']:.2f}%**" if ra is not None else "n/a")
         + "; scores: " + ", ".join(f"`{used[c].split('/')[-1]}` {ang[c][0]:.3f}" for c in sorted(ang, key=lambda c: ang[c][0])),
         f"- medoid rule (no base): `{res['medoid_pick']}` -> oracle rel. error "
         + (f"**{100*res['medoid_oracle_rel']:.2f}%**" if res['medoid_oracle_rel'] is not None else "n/a"),
         "- orthogonal apex over chain representatives (no base): "
         + (f"**{100*apex['oracle_rel']:.2f}%**, predicted ‖h‖ "
            + (f"{100*apex['pred_h_rel']:.2f}%" if apex['pred_h_rel'] else "n/a") if apex else "n/a"),
         "", "| variant | cluster | post-trained cluster? | dist to post (no base) | ‖θ‖ (no base) | ‖θ−θ_base‖/‖θ_base‖ (oracle) |",
         "|---|---:|---|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: r["oracle_rel_to_base"]):
        dp = f"{r['dist_to_post']:.3f}" if r["dist_to_post"] is not None else "—"
        L.append(f"| `{r['variant']}` | {r['cluster']} | {'yes' if r['post_cluster'] else 'no'} | {dp} | "
                 f"{r['norm']:.2f} | {100*r['oracle_rel_to_base']:.2f}% |")
    L += ["", "Skipped / coverage: " + "; ".join(f"`{k}` {v}" for k, v in notes.items())]
    open(args.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
