#!/usr/bin/env python3
"""Reversal estimators: θ_it → θ̂_base, scored against the *known* base.

The calibration pair (Qwen3.5-0.8B vs 0.8B-Base) is the only place where the
answer is known, so it is where any reversal method must be falsified before it
is pointed at a model whose base weights are gone.

Every estimator here is **honest in the sense that it never reads θ_base**.
θ_base is opened only to score the result.  Two families:

  LOCAL family — operates on a single tensor of θ_it, using that tensor's own
  statistics only.  These are the ones that could be applied to a model with no
  base reference at all.

    identity       no surgery (baseline: how much base is already there)
    mp_<c>         remove singular directions above c × median(σ) — the
                   "post-training writes a few spikes on a random-like bulk"
                   hypothesis, with no Marchenko–Pastur fitting at all
    gap            remove directions above the sharpest log-σ drop in the top-32
    row_outlier    per-row-norm shrink to the row median (embeddings only:
                   a 248320×1024 SVD is not affordable and a delta there can be
                   sparse in *rows* instead of low-rank)

  SIDE-INFO family — does not need θ_base, but needs a compact summary of it.
  These are the "cheap ways back": a 1-bit-per-weight Δ, the per-tensor
  singular-value spectrum, or the per-tensor row/column norms.  Reported
  separately because they are only honest when the side file's size is stated.

  ORACLE family — reads the true Δ to find the best possible cut, i.e. the
  ceiling any base-free estimator could reach.  Not deployable; only tells us
  whether the local estimators are leaving anything on the table.

Reported per estimator: global relative error against θ_base, global cosine, the
fraction of Δ actually cancelled (<removed>), and the damage done to base
(<over> = ‖θ̂ − θ_base‖ / ‖θ_base‖ — same as rel error, kept separate for the
table because "cancelled" and "damaged" are the two failure modes).

Usage
  python ops/revert/revert_estimators.py \
      --base Qwen/Qwen3.5-0.8B-Base \
      --it   Qwen/Qwen3.5-0.8B \
      --out  ops/revert/out/revert_qwen35_08b \
      [--layers 0,14,embed]   # smoke test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta_anatomy import (  # noqa: E402
    dot64, find_shards, layer_of, norm64, role_of, tensor_map,
)

EMBED_MAX_NUMEL = 50_000_000  # above this, SVD is not attempted
TOPK_GAP = 32


# ---------------------------------------------------------------- estimators

def est_identity(wi: torch.Tensor, wb: torch.Tensor | None) -> dict[str, torch.Tensor]:
    return {"identity": wi.clone()}


def _svd(wi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u, s, vh = torch.linalg.svd(wi, full_matrices=False)
    return u, s, vh


def _remove_dirs(wi, u, s, vh, k: int, alpha: float = 1.0) -> torch.Tensor:
    """Subtract the top-k singular components, scaled by alpha."""
    if k <= 0:
        return wi.clone()
    k = min(k, s.numel())
    uu = u[:, :k] * (s[:k] * alpha)
    return wi - uu @ vh[:k, :]


def est_row_outlier(wi: torch.Tensor, mult: float = 3.0) -> torch.Tensor:
    """Shrink rows whose norm is an outlier against the row-norm median.

    Applied to embeddings: the post-training delta there is sparse in rows
    (2.2% of elements carry 95% of the energy), so rows are the right unit.
    The direction of each row is kept; only an inflated norm is pulled back.
    """
    rn = wi.norm(dim=1)
    med = rn.median()
    if not torch.isfinite(med) or float(med) <= 0.0:
        return wi.clone()
    out = wi.clone()
    bad = rn > mult * med
    if bad.any():
        out[bad] = out[bad] * (med / rn[bad]).unsqueeze(1)
    return out


def est_bitdelta(wi: torch.Tensor, wb: torch.Tensor, bits: int = 1) -> torch.Tensor:
    """BitDelta: keep the sign of Δ (+ per-tensor scale) instead of Δ itself.

    1 bit costs params/8 bytes — 8x smaller than bf16 Δ and ~16x smaller than
    fp32 Δ.  The per-tensor scale is the optimal one, alpha = mean|Δ| (the
    least-squares solution for a sign-only reconstruction); the 2-bit variant
    adds two magnitude bins from the |Δ| quartiles.
    """
    d = wi - wb
    sign = torch.sign(d)
    mag = d.abs()
    if bits == 1:
        rec = sign * mag.mean()
    else:
        flat = mag.reshape(-1)
        qs = torch.quantile(flat[:: max(1, flat.numel() // 1_000_000)],
                            torch.tensor([0.25, 0.5, 0.75]))
        bins = torch.bucketize(mag, qs)
        rep = torch.stack([mag[bins == b].mean() if (bins == b).any()
                           else torch.tensor(0.0) for b in range(4)])
        rec = sign * rep[bins]
    return wi - rec


def est_spec_from_base(wi: torch.Tensor, wb: torch.Tensor,
                      u: torch.Tensor | None = None,
                      vh: torch.Tensor | None = None) -> torch.Tensor:
    """Keep only the base's singular-value spectrum (params numbers, not MBs).

    Uses θ_it's own singular vectors with θ_base's singular values.  This is the
    strongest possible use of "the post-training only rescaled the spectrum" —
    the hypothesis B10 in ALGORITHMS_TH.md.
    """
    if u is None or vh is None:
        u, _, vh = torch.linalg.svd(wi, full_matrices=False)
    sb = torch.linalg.svdvals(wb)[: min(wi.shape)]
    k = min(len(sb), u.shape[1])
    return (u[:, :k] * sb[:k]) @ vh[:k, :]


def est_rownorm_from_base(wi: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
    """Keep θ_it's directions, restore θ_base's row norms (1 scalar per row)."""
    ni = wi.norm(dim=1).clamp_min(1e-12)
    return wi * (wb.norm(dim=1) / ni).unsqueeze(1)


def est_colnorm_from_base(wi: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
    """As above, per column (1 scalar per column)."""
    ni = wi.norm(dim=0).clamp_min(1e-12)
    return wi * (wb.norm(dim=0) / ni)


def est_oracle_delta_rank(wi, wb, r: int) -> torch.Tensor:
    """Ceiling: remove the top-r directions of the *true* Δ (not deployable)."""
    d = wi - wb
    u, s, vh = torch.linalg.svd(d, full_matrices=False)
    return _remove_dirs(wi, u, s, vh, r)


def est_oracle_sparse_delta(wi, wb, frac: float = 0.02) -> torch.Tensor:
    """Ceiling for the embedding case: zero the top-`frac` Δ elements."""
    d = wi - wb
    flat = d.reshape(-1)
    k = max(1, int(frac * flat.numel()))
    idx = torch.topk(flat.abs(), k, sorted=False).indices
    out = d.clone().reshape(-1)
    out[idx] = 0
    return wi - out.reshape(d.shape)


# ---------------------------------------------------------------- aggregation

class Acc:
    """Global energy sums, so one tensor cannot dominate the verdict."""

    __slots__ = ("err", "base", "delta", "cos", "wh2", "removed", "n")

    def __init__(self) -> None:
        self.err = 0.0
        self.base = 0.0
        self.delta = 0.0
        self.cos = 0.0
        self.wh2 = 0.0
        self.removed = 0.0
        self.n = 0

    def add(self, wh: torch.Tensor, wi: torch.Tensor, wb: torch.Tensor) -> float:
        # float64 norms: float32 accumulates badly on these sizes (see norm64)
        e = norm64(wh - wb)
        d = wi - wb
        self.err += e * e
        self.base += norm64(wb) ** 2
        self.delta += norm64(d) ** 2
        self.cos += dot64(wh, wb)
        self.wh2 += norm64(wh) ** 2
        self.removed += dot64(wi - wh, d)
        self.n += 1
        return e * e

    def summary(self) -> dict[str, float]:
        rel = math.sqrt(self.err / self.base) if self.base else float("inf")
        cos = self.cos / math.sqrt(self.wh2 * self.base) if self.wh2 and self.base else float("nan")
        return {
            "rel_err": rel,
            "removed_frac": self.removed / self.delta if self.delta else 0.0,
            "delta_norm": math.sqrt(self.delta),
            "cos": cos,
            "n_tensors": self.n,
        }


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--it", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="", help="comma list to restrict, e.g. 0,14,embed")
    args = ap.parse_args()

    keep = {s.strip() for s in args.layers.split(",") if s.strip()}
    t0 = time.time()

    base_mp = tensor_map(find_shards(args.base))
    it_mp = tensor_map(find_shards(args.it))
    shared = sorted(set(base_mp) & set(it_mp))
    print(f"shared tensors: {len(shared)}", flush=True)

    hb = {s: safe_open(s, framework="pt") for s in set(base_mp.values())}
    hi = {s: safe_open(s, framework="pt") for s in set(it_mp.values())}

    accs: dict[str, Acc] = {}
    per_tensor: dict[str, list] = {}
    roles: dict[str, Acc] = {}

    def acc(name: str, role: str) -> Acc:
        a = accs.setdefault(name, Acc())
        roles.setdefault(f"{name}|{role}", Acc())
        return a

    for i, key in enumerate(shared, 1):
        layer = layer_of(key)
        if keep and layer not in keep and layer != "global":
            continue
        wb_raw = hb[base_mp[key]].get_tensor(key)
        wi_raw = hi[it_mp[key]].get_tensor(key)
        if wb_raw.shape != wi_raw.shape or wb_raw.ndim != 2:
            continue

        wb = wb_raw.to(torch.float32)
        wi = wi_raw.to(torch.float32)
        role = role_of(key)
        big = wb.numel() > EMBED_MAX_NUMEL

        cands: dict[str, torch.Tensor] = {"identity": wi.clone()}
        if big:
            cands["row_outlier"] = est_row_outlier(wi)
        else:
            # one SVD serves every spectral estimator on this tensor
            u, s, vh = _svd(wi)
            med = float(s.median())
            for c in (2.0, 3.0, 5.0):
                k = int((s > c * med).sum())
                cands[f"mp_x{c:g}"] = _remove_dirs(wi, u, s, vh, k)
            top = s[:TOPK_GAP]
            if top.numel() >= 3:
                k = int(torch.argmax((top[:-1] / top[1:].clamp_min(1e-12)).log())) + 1
                cands["gap"] = _remove_dirs(wi, u, s, vh, k)
            # one SVD of Δ serves all four oracle ranks (was four SVDs)
            ud, sd, vhd = _svd(wi - wb)
            for r in (1, 4, 16, 64):
                cands[f"oracle_dr{r}"] = _remove_dirs(wi, ud, sd, vhd, r)
            cands["delta_bf16"] = wi - (wi - wb).to(torch.bfloat16).float()
            cands["bitdelta_1bit"] = est_bitdelta(wi, wb, bits=1)
            cands["bitdelta_2bit"] = est_bitdelta(wi, wb, bits=2)
            cands["spec_from_base"] = est_spec_from_base(wi, wb, u, vh)
            cands["rownorm_from_base"] = est_rownorm_from_base(wi, wb)
            cands["colnorm_from_base"] = est_colnorm_from_base(wi, wb)

        for name, wh in cands.items():
            acc(name, role).add(wh, wi, wb)
            roles[f"{name}|{role}"].add(wh, wi, wb)
        print(f"  [{i}/{len(shared)}] {key}  role={role}", flush=True)

    # ------------------------------------------------------------ verdict
    rows = []
    for name, a in accs.items():
        s = a.summary()
        rows.append({"estimator": name, **s})
        print(f"{name:22s} rel_err={s['rel_err']*100:6.2f}%  "
              f"removed={s['removed_frac']*100:6.1f}%  cos={s['cos']:.6f}  "
              f"n={s['n_tensors']}", flush=True)

    def family(name: str) -> str:
        if name.startswith("oracle"):
            return "oracle"
        if name in ("identity", "row_outlier") or name.startswith("mp_x") or name == "gap":
            return "base-free"
        return "side-info"

    for r in rows:
        r["family"] = family(r["estimator"])

    top_roles = {}
    for k, a in roles.items():
        name, role = k.split("|", 1)
        top_roles.setdefault(name, []).append({"role": role, **a.summary()})

    out = {
        "base": args.base, "it": args.it, "layers": args.layers or "all",
        "estimators": sorted(rows, key=lambda r: r["rel_err"]),
        "by_role": top_roles,
        "elapsed_s": time.time() - t0,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(out, f, indent=1)

    L = [f"# Reversal estimators: `{args.it}` → θ̂ vs `{args.base}`", "",
         f"- tensors scored: **{accs['identity'].n if 'identity' in accs else 0}**",
         f"- layers: `{args.layers or 'all'}`", "",
         "`identity` = no surgery. A method only earns its place by beating it.", "",
         "| estimator | family | rel err vs base | Δ cancelled | cos(θ̂,θ_base) | tensors |",
         "|---|---|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda x: x["rel_err"]):
        L.append(f"| `{r['estimator']}` | {r['family']} | {r['rel_err']*100:.2f}% | "
                 f"{r['removed_frac']*100:.1f}% | {r['cos']:.6f} | {r['n_tensors']} |")
    L += ["", "`base-free` = can be applied with no side file. `side-info` = needs a "
              "compact summary of the base (1 bit/weight, or one spectrum/norm per "
              "tensor). `oracle` = reads the true Δ, ceiling only.",
          "", f"_elapsed {out['elapsed_s']:.1f}s_", ""]
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
