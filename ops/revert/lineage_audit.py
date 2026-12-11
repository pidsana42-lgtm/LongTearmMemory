#!/usr/bin/env python3
"""Lineage gate: is `--base` really the *pretrain ancestor* of `--it`?

Every W-restore claim rests on one assumption that is never checked in the
literature: that the pair of checkpoints you downloaded is actually
parent→child.  Gemma 3 1B shows what happens when it is false (REPORT 6.10):
Δ = 1.3·‖W‖, embeddings at cos 0.28, and every anatomy/rank/estimator number
measured on that "delta" is meaningless.

This tool answers the question *before* any analysis, from weights only, and
returns a verdict plus the evidence.  Four independent tests, each cheap:

  keys/shapes   same tensor names and shapes?  (different architecture → stop)
  global rel    ‖θ_it − θ_base‖ / ‖θ_base‖  — a post-training update is
                1–15%; a different training run is ~100%+
  embed rows    JL-projected nearest-neighbour match between embedding rows.
                A shared vocabulary table (identity, or a row permutation)
                gives >= 99% of sampled rows a base row at cos >= 0.99;
                unrelated runs never do.  Row-norm multisets are compared as
                well, because a permutation preserves them exactly.
  q_proj        cos at L0 / middle / last, *and* cos against the transpose —
                catches a checkpoint stored in the other layout convention,
                which otherwise looks like an unrelated model.

Usage
  python ops/revert/lineage_audit.py --pairs qwen35,qwen25,qwen3,smollm2,gemma3
  python ops/revert/lineage_audit.py --it REPO --base REPO --out out/lineage_x

Writes <out>.json and <out>.md (one table for all pairs).  Runs on CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta_anatomy import find_shards, norm64, tensor_map  # noqa: E402

SAMPLE_ROWS = 1024
JL_DIM = 128
MATCH_THR = 0.99
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ------------------------------------------------------------------ helpers
def flat_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).to(torch.float32)
    b = b.reshape(-1).to(torch.float32)
    na, nb = norm64(a), norm64(b)
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return sum(float((a[i:i + (1 << 22)].to(torch.float64)
                      * b[i:i + (1 << 22)].to(torch.float64)).sum())
               for i in range(0, a.numel(), 1 << 22)) / (na * nb)


def sorted_norm_rel(wa: torch.Tensor, wb: torch.Tensor) -> float:
    """Distance between sorted row-norm multisets (permutation invariant)."""
    if wa.ndim != 2:
        return float("nan")
    a = wa.float().norm(dim=1).sort().values.to(torch.float64)
    b = wb.float().norm(dim=1).sort().values.to(torch.float64)
    nb = float(b.norm())
    return float((a - b).norm()) / nb if nb else float("nan")


def row_match(emb_it: torch.Tensor, emb_base: torch.Tensor) -> dict:
    """Fraction of sampled it-rows whose best base row is at cos >= 0.99.

    JL projection keeps this affordable for a 262k×2048 embedding; the winning
    candidate is then rescored exactly, so the reported cosine is not an
    approximation.
    """
    if emb_it.shape != emb_base.shape:
        return {"error": f"shape {tuple(emb_it.shape)} vs {tuple(emb_base.shape)}"}
    it = emb_it.float()
    ba = emb_base.float()
    g = torch.Generator().manual_seed(0)
    r = torch.randn(it.shape[1], JL_DIM, generator=g)
    bproj = F.normalize(ba @ r, dim=1)
    idx = torch.randperm(it.shape[0], generator=g)[:SAMPLE_ROWS]
    iproj = F.normalize(it[idx] @ r, dim=1)
    best = torch.empty(len(idx))
    for i in range(0, len(idx), 64):
        sims = iproj[i:i + 64] @ bproj.T
        top = sims.topk(4, dim=1).indices
        for j in range(top.shape[0]):
            cand = ba[top[j]]
            best[i + j] = F.cosine_similarity(it[idx[i + j]].unsqueeze(0), cand).max()
    return {"sampled": int(len(idx)),
            "mean_best_cos": round(float(best.mean()), 4),
            "median_best_cos": round(float(best.median()), 4),
            "frac_ge_099": round(float((best >= MATCH_THR).float().mean()), 4)}


def pick_keys(keys: list[str]) -> dict:
    """Representative 2-D tensors: embed, and q_proj/up_proj at 3 depths."""
    out = {}
    emb = [k for k in keys if k.endswith("embed_tokens.weight")]
    if emb:
        out["embed"] = emb[0]
    layers = sorted({int(m.group(1)) for k in keys
                     for m in [re.search(r"layers\.(\d+)\.", k)] if m})
    if not layers:
        return out
    for tag, li in (("L0", layers[0]), ("Lmid", layers[len(layers) // 2]),
                    ("Llast", layers[-1])):
        for pat, name in (("q_proj", "q_proj"), ("up_proj", "up_proj")):
            hit = [k for k in keys
                   if f"layers.{li}." in k and k.endswith(pat + ".weight")
                   and k not in out.values()]
            if hit:
                out[f"{tag}.{name}"] = hit[0]
    return out


# ------------------------------------------------------------------ one pair
def resolve(repo: str) -> str:
    """A local base may be written relative to the project root, not the cwd."""
    if os.path.isdir(repo):
        return repo
    cand = os.path.join(ROOT, repo)
    return cand if os.path.isdir(cand) else repo


def audit(it_repo: str, base_repo: str, name: str = "") -> dict:
    t0 = time.time()
    it_repo, base_repo = resolve(it_repo), resolve(base_repo)
    it_mp = tensor_map(find_shards(it_repo))
    b_mp = tensor_map(find_shards(base_repo))
    shared = sorted(set(it_mp) & set(b_mp))
    only_it = sorted(set(it_mp) - set(b_mp))
    only_b = sorted(set(b_mp) - set(it_mp))
    hi = {s: safe_open(s, framework="pt") for s in set(it_mp.values())}
    hb = {s: safe_open(s, framework="pt") for s in set(b_mp.values())}

    shape_bad, params = [], 0
    err2 = base2 = err2d = base2d = base1d = 0.0
    for key in shared:
        wi = hi[it_mp[key]].get_tensor(key)
        wb = hb[b_mp[key]].get_tensor(key)
        if wi.shape != wb.shape:
            shape_bad.append(key)
            continue
        params += wb.numel()
        de = norm64((wi.float() - wb.float())) ** 2
        be = norm64(wb.float()) ** 2
        err2 += de
        base2 += be
        if wb.ndim >= 2:          # 2-D/4-D only: the report's convention
            err2d += de
            base2d += be
        else:
            base1d += be
    rel = math.sqrt(err2 / base2) if base2 else float("inf")
    rel_2d = math.sqrt(err2d / base2d) if base2d else float("inf")

    picks = pick_keys(shared)
    detail = {}
    transposed = False
    for tag, key in picks.items():
        wi = hi[it_mp[key]].get_tensor(key).float()
        wb = hb[b_mp[key]].get_tensor(key).float()
        d = {"shape": list(wi.shape), "cos": round(flat_cos(wi, wb), 4),
             "sorted_row_norm_rel": round(sorted_norm_rel(wi, wb), 4),
             "row_rel": round(norm64(wi - wb) / norm64(wb), 4) if norm64(wb) else None}
        if wi.ndim == 2 and wi.shape[0] == wi.shape[1]:
            ct = flat_cos(wi, wb.T)
            d["cos_transposed"] = round(ct, 4)
            if ct - d["cos"] > 0.5 and ct > 0.9:
                transposed = True
        if tag == "embed":
            d["row_match"] = row_match(wi, wb)
        detail[tag] = d

    emb = detail.get("embed", {}).get("row_match", {})
    med = emb.get("median_best_cos")
    if shape_bad or len(shared) < 0.5 * max(len(it_mp), len(b_mp)):
        verdict = "architecture-mismatch"
    elif rel_2d < 0.02:
        verdict = "same-checkpoint"
    elif transposed:
        verdict = "parent-child (stored transposed)"
    elif med is not None and med >= 0.90:
        verdict = "parent-child" if rel_2d < 0.20 else "parent-child (large update)"
    elif med is not None and med >= 0.50:
        verdict = "partial-lineage"
    else:
        verdict = "unrelated (sibling run)"

    return {
        "pair": name or f"{os.path.basename(base_repo)}->{os.path.basename(it_repo)}",
        "it": it_repo, "base": base_repo, "verdict": verdict,
        "shared_tensors": len(shared), "only_it": len(only_it),
        "only_base": len(only_b), "shape_mismatch": shape_bad[:10],
        "params": params, "global_rel": round(rel, 4),
        "global_rel_2d": round(rel_2d, 4),
        # reported so a diluted global number is never read as a small delta:
        # Gemma 3's 1-D RMSNorm weights alone hold 13% of base energy at rel 0.37
        "base_energy_share_1d": round(base1d / base2, 4) if base2 else None,
        "embed_row_match": emb, "detail": detail,
        "cost": {"base_bf16_gib": round(params * 2 / 2 ** 30, 2),
                 "delta_fp32_gib": round(params * 4 / 2 ** 30, 2),
                 "bitdelta_1bit_mib": round(params / 8 / 2 ** 20, 1)},
        "elapsed_s": round(time.time() - t0, 1),
    }


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="",
                    help="comma list from abliterate.PAIRS, or 'all'")
    ap.add_argument("--it", default="")
    ap.add_argument("--base", default="")
    ap.add_argument("--name", default="ad-hoc",
                    help="row label for the --it/--base ad-hoc pair")
    ap.add_argument("--out", default="ops/revert/out/lineage_audit")
    args = ap.parse_args()

    jobs = []
    if args.it and args.base:
        jobs = [(args.it, args.base, args.name)]
    else:
        from abliterate import PAIRS
        names = (sorted(PAIRS) if args.pairs in ("", "all")
                 else [s.strip() for s in args.pairs.split(",")])
        jobs = [(PAIRS[n]["it"], PAIRS[n]["base"], n) for n in names]

    results = []
    for it_repo, base_repo, name in jobs:
        print(f"== {name}: {base_repo} -> {it_repo}", flush=True)
        try:
            r = audit(it_repo, base_repo, name)
        except Exception as e:  # a missing local base must not kill the batch
            print(f"   FAILED: {type(e).__name__}: {e}", flush=True)
            results.append({"pair": name, "it": it_repo, "base": base_repo,
                            "verdict": f"error: {type(e).__name__}", "detail": {}})
            continue
        print(f"   verdict={r['verdict']}  rel2d={r['global_rel_2d']}  "
              f"embed_median_cos={r['embed_row_match'].get('median_best_cos')}",
              flush=True)
        results.append(r)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump({"audits": results}, f, indent=1)

    L = ["# Lineage gate — which checkpoint is the pretrain ancestor?", "",
         "Run before any Δ/anatomy/W-restore work. `embed frac>=.99` = share of "
         "sampled it-embedding rows whose nearest base row is at cos ≥ 0.99 "
         "(a shared vocabulary table, possibly permuted); `global rel` = "
         "‖θ_it − θ_base‖/‖θ_base‖ (post-training is 1–15%, an unrelated run "
         "is ≥ 100%).", "",
         "| pair | verdict | shared | ‖Δ‖/‖θ‖ (2-D) | ‖Δ‖/‖θ‖ (all) | embed median best cos | embed frac≥.99 | L0 q_proj cos | L0 q_proj cos(W_it, W_baseᵀ) |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        d = r.get("detail", {})
        emb = r.get("embed_row_match") or {}
        q = d.get("L0.q_proj", {})
        L.append(f"| `{r['pair']}` | **{r['verdict']}** | {r.get('shared_tensors', 0)} | "
                 f"{r.get('global_rel_2d', '—')} | {r.get('global_rel', '—')} | "
                 f"{emb.get('median_best_cos', '—')} | {emb.get('frac_ge_099', '—')} | "
                 f"{q.get('cos', '—')} | {q.get('cos_transposed', '—')} |")
    L += ["", "## Recovery cost per pair", "",
          "| pair | params | base bf16 | Δ fp32 | 1-bit Δ |", "|---|---:|---:|---:|---:|"]
    for r in results:
        c = r.get("cost")
        if not c:
            continue
        L.append(f"| `{r['pair']}` | {r['params']/1e6:.0f}M | {c['base_bf16_gib']} GiB | "
                 f"{c['delta_fp32_gib']} GiB | {c['bitdelta_1bit_mib']} MiB |")
    L += ["", "## Embedding evidence", ""]
    for r in results:
        emb = r.get("embed_row_match")
        if not emb or "error" in emb:
            continue
        L.append(f"- `{r['pair']}`: median best cos **{emb['median_best_cos']}**, "
                 f"{emb['frac_ge_099']*100:.1f}% of {emb['sampled']} sampled rows ≥ 0.99")
    L += ["", "_weights only; no model load, no forward pass_", ""]
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    print(f"wrote {args.out}.json / .md")


if __name__ == "__main__":
    main()
