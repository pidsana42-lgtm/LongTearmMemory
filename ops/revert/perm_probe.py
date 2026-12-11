#!/usr/bin/env python3
"""Is a huge Δ a real weight change, or just a different row/column layout?

The anatomy found two tensors whose Δ has nearly the norm of θ_base and is nearly
orthogonal to it:

    layers.0.mlp.up_proj              base |W|=47.8   |Δ|=47.0   rel= 98.4%
    layers.14.linear_attn.in_proj_qkv  base |W|=64.6   |Δ|=60.8   rel= 94.0%

while every other layer of the same role sits at rel = 4–10%.  SFT does not
rewrite one layer's projection to 98% and leave its 23 siblings at 7%, so before
any of that energy is read as "post-training", it has to be ruled out that the
two repos simply *order the rows differently* (fused q/k/v packing, grouped-q
interleaving, a transposed store, a different dtype layout).  A permutation
leaves ||W|| unchanged, leaves the *multiset of row norms* unchanged, and leaves
the multiset of *column* norms unchanged — which is what this probe measures:

  rows_sorted   ‖sorted(row_norms_it) − sorted(row_norms_base)‖ / ‖·‖
                ~0 means the rows are the same vectors in a different order
  cols_sorted   same over columns (catches a transpose / fused-axis reorder)
  fro           multi-set test on the whole matrix's singular values (layout-free)
  nn_match      for every base row, cosine to its nearest instruct row; the
                fraction matched above 0.99 is how much of the tensor is a
                pure permutation

A permutation is *exactly* reversible: θ_base = P(θ_it) with no training, no
statistics, no approximation.  A real change is not.

Usage
  python ops/revert/perm_probe.py \
      --base <base safetensors etc> --it Qwen/Qwen3.5-0.8B \
      --keys layers.0.mlp.up_proj.weight,layers.14.linear_attn.in_proj_qkv.weight
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta_anatomy import find_shards, norm64, tensor_map  # noqa: E402


def resolve_key(want: str, keys: list[str]) -> str:
    """Resolve a user-supplied key fragment to one real key.

    Prefer the language model over the MTP head and the vision tower: `layers.0`
    matches both `model.language_model.layers.0...` and `mtp.layers.0...`, and
    silently probing the wrong one is how a report ends up describing a tensor
    nobody asked about.
    """
    hits = [k for k in keys if k.endswith(want) or want in k]
    if not hits:
        raise SystemExit(f"no key matching {want}")
    hits.sort(key=lambda k: (not k.startswith("model.language_model."), len(k)))
    if len(hits) > 1 and hits[1].endswith(want):
        print(f"  (ambiguous '{want}' → {len(hits)} keys, using {hits[0]})")
    return hits[0]


def sorted_multiset_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a = torch.sort(a).values
    b = torch.sort(b).values
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def nn_match(wb: torch.Tensor, wi: torch.Tensor, thresh: float = 0.99) -> tuple[float, float]:
    """Fraction of base rows whose nearest instruct row has cos ≥ thresh.

    Both sides are unit-normalised; the nearest neighbour is a plain matmul, so
    this is O(m²n) which is fine for m ≤ 8192.
    """
    bn = wb.norm(dim=1, keepdim=True).clamp_min(1e-12)
    inn = wi.norm(dim=1, keepdim=True).clamp_min(1e-12)
    best = torch.zeros(wb.shape[0])
    chunk = 1024
    for i in range(0, wb.shape[0], chunk):
        sim = (wb[i:i + chunk] / bn[i:i + chunk]) @ (wi / inn).T
        best[i:i + chunk] = sim.max(dim=1).values
    return float((best >= thresh).float().mean()), float(best.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--it", required=True)
    ap.add_argument("--keys", required=True)
    args = ap.parse_args()

    base_mp = tensor_map(find_shards(args.base))
    it_mp = tensor_map(find_shards(args.it))
    hb = {s: safe_open(s, framework="pt") for s in set(base_mp.values())}
    hi = {s: safe_open(s, framework="pt") for s in set(it_mp.values())}
    it_keys = list(it_mp)

    for want in args.keys.split(","):
        want = want.strip()
        if not want:
            continue
        kb = resolve_key(want, list(base_mp))
        ki = resolve_key(want, it_keys)
        wb = hb[base_mp[kb]].get_tensor(kb).to(torch.float32)
        wi = hi[it_mp[ki]].get_tensor(ki).to(torch.float32)
        print(f"\n=== {ki}  {tuple(wb.shape)} vs {tuple(wi.shape)}", flush=True)
        if wb.shape != wi.shape:
            print("  SHAPE MISMATCH — transpose/layout candidate")
            continue

        rn_b = wb.norm(dim=1)
        rn_i = wi.norm(dim=1)
        cn_b = wb.norm(dim=0)
        cn_i = wi.norm(dim=0)
        if wb.numel() <= 50_000_000:
            sb = torch.linalg.svdvals(wb.double()).float()
            si = torch.linalg.svdvals(wi.double()).float()
        else:
            sb = si = None
        frac, cos_mean = nn_match(wb, wi) if wb.shape[0] <= 32000 else (float("nan"), float("nan"))

        print(f"  rows_sorted  {sorted_multiset_err(rn_i, rn_b) * 100:7.3f}%")
        print(f"  cols_sorted  {sorted_multiset_err(cn_i, cn_b) * 100:7.3f}%")
        nb, ni = norm64(wb), norm64(wi)
        print(f"  fro_rel      {abs(nb - ni) / nb * 100:7.3f}%")
        if sb is not None:
            print(f"  sv_sorted    {sorted_multiset_err(si, sb) * 100:7.3f}%")
        else:
            print("  sv_sorted    (skipped: tensor too large for a full SVD)")
        if frac == frac:
            print(f"  nn_match≥.99 {frac * 100:6.2f}%   mean_best_cos={cos_mean:.4f}")
        else:
            print("  nn_match     (skipped: too many rows for an O(m²) match)")
        print(f"  |W_base|={nb:.1f}  |W_it|={ni:.1f}  |Δ|={norm64(wi - wb):.1f}", flush=True)


if __name__ == "__main__":
    main()
