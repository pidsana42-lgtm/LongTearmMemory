#!/usr/bin/env python3
"""Can the *sign field* of Δ be predicted from θ_it alone — and does it transfer across scale?

Why this test and not another estimator.  The measured facts (§6.13, §6.19,
§6.26) leave exactly one candidate signal:

    Δ 1 bit (sign only)        -> rel err 4.76%, 61% of Δ recovered
    Δ magnitude only           -> 4–5% of Δ recovered (spectrum / row-norm)
    any direction from θ_it    -> cos(edit, −Δ) ≈ 0.00, worse than not touching

So the recoverable information lives in *which way each weight moves*, not in
how far.  If sign(Δ_i) is predictable from features of θ_it alone, a base-free
pool of *no gradient* is enough:  Δ̂_i = ŝ_i · c(role, depth), where the
per-cell magnitude c is borrowed from a **smaller sibling pair of the same
family whose base is public**.  That is the only information class a hidden
base leaves on the table (averaging children leaks the base only when the base
is already published, §6.20).

Falsification bar, both published: identity (do nothing) = ‖Δ‖/‖θ_base‖ ≈ 8.5%
on Qwen2.5-0.5B, and oracle rank-64 of the *true* Δ = 4.93%.  A base-free
estimator that cannot beat the oracle-64 bar adds nothing that a 64-dim
summary of a Δ you do not have would.

What is measured here
  fit    : counting table P(sign Δ | role, depth, sign w, |w| bin, row sign,
           col sign) plus per-cell mean |Δ|, from the *small* pair
  test   : the same table applied to the *large* pair, scored against the real
           Δ of that pair (base used only for scoring — it is ground truth)
  controls: exact sign (ceiling), permuted sign (does magnitude alone explain
           the number?), sign(w_it) alone, constant +1, identity

Usage
  python ops/revert/sign_prior.py --fit qwen25_05 --test qwen25_15 \
      --out ops/revert/out/sign_prior_05to15 --save
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta_anatomy import find_shards, tensor_map  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# same-family ladders with public bases, all inside one HF cache
PAIRS = {
    "qwen25_05": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"),
    "qwen25_15": ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    "qwen25_3": ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"),
    "qwen3_06": ("Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B"),
    "smollm2_360": ("HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M-Instruct"),
}

ROLES = ["attn/q_proj", "attn/k_proj", "attn/v_proj", "attn/o_proj",
         "mlp/gate_proj", "mlp/up_proj", "mlp/down_proj",
         "embed", "lm_head", "norm", "other"]
DIM_NAMES = ["role", "depth", "sign_w", "abs_w_bin", "sign_rowmean", "sign_colmean"]
DIMS = [len(ROLES), 11, 2, 7, 2, 2]          # 11 depth slots: 10 bins + "global"
SIZE = int(np.prod(DIMS))
# |w| / tensor RMS -> 7 bins.  Quantile bins per tensor would need a sort of a
# 200M-element tensor per side; RMS units are scale-free and computed in the
# same streaming pass as the column mean.
Q_EDGES = (0.1, 0.25, 0.5, 0.75, 1.25, 2.0)   # 6 edges -> bins 0..6
ROWS = 4096


def role_of(key: str) -> str:
    if key.endswith("embed_tokens.weight"):
        return "embed"
    if key == "lm_head.weight" or key.endswith(".lm_head.weight"):
        return "lm_head"
    if "norm" in key:
        return "norm"
    for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if key.endswith(p + ".weight"):
            return "attn/" + p
    for p in ("gate_proj", "up_proj", "down_proj"):
        if key.endswith(p + ".weight"):
            return "mlp/" + p
    return "other"


def depth_index(key: str, n_layers: int) -> int:
    m = re.search(r"layers\.(\d+)\.", key)
    if not m:
        return 10                            # token-level tensor: own slot
    return min(9, int(int(m.group(1)) * 10 / max(1, n_layers)))


def layer_count(keys) -> int:
    ns = [int(m.group(1)) for k in keys for m in [re.search(r"layers\.(\d+)\.", k)] if m]
    return (max(ns) + 1) if ns else 1


def encode(role_i: int, depth_i: int, sw: torch.Tensor, q: torch.Tensor,
           rs: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
    """Flatten a feature tuple into one int64 cell id (broadcast over the tensor)."""
    idx = torch.full(sw.shape, role_i * DIMS[1] + depth_i, dtype=torch.int64)
    idx = idx * DIMS[2] + sw.to(torch.int64)
    idx = idx * DIMS[3] + q.to(torch.int64)
    idx = idx * DIMS[4] + rs.to(torch.int64)
    idx = idx * DIMS[5] + cs.to(torch.int64)
    return idx


def chunks(t: torch.Tensor):
    if t.ndim < 2:
        yield 0, t
        return
    for i in range(0, t.shape[0], ROWS):
        yield i, t[i:i + ROWS]


def tensor_shape_stats(wit: torch.Tensor) -> tuple[float, torch.Tensor]:
    """RMS of |w| and the column-mean sign, one streaming pass over θ_it."""
    numel = wit.numel()
    ssq, colsum = 0.0, None
    for _i, c in chunks(wit):
        f = c.float()
        ssq += float((f * f).sum())
        if f.ndim == 2:
            colsum = f.sum(0) if colsum is None else colsum + f.sum(0)
    rms = math.sqrt(ssq / numel) if numel else 1.0
    if colsum is None:
        cs = torch.zeros(1, dtype=torch.int64)
    else:
        cs = (colsum >= 0).to(torch.int64)
    return (rms if rms > 0 else 1.0), cs


class Accum:
    """Counting table: n, n_pos, sum|Δ| per cell."""

    def __init__(self) -> None:
        self.n = torch.zeros(SIZE, dtype=torch.float64)
        self.npos = torch.zeros(SIZE, dtype=torch.float64)
        self.sumabs = torch.zeros(SIZE, dtype=torch.float64)
        self.sum2 = torch.zeros(SIZE, dtype=torch.float64)

    def add(self, idx: torch.Tensor, dpos: torch.Tensor, dabs: torch.Tensor) -> None:
        flat = idx.reshape(-1)
        self.n += torch.bincount(flat, minlength=SIZE).double()
        self.npos += torch.bincount(flat, weights=dpos.reshape(-1).double(), minlength=SIZE)
        da = dabs.reshape(-1).double()
        self.sumabs += torch.bincount(flat, weights=da, minlength=SIZE)
        self.sum2 += torch.bincount(flat, weights=da * da, minlength=SIZE)

    def estimate(self, min_count: int = 200) -> dict:
        n = self.n
        ok = n >= min_count
        pos_frac = torch.where(ok, self.npos / n.clamp_min(1), torch.zeros_like(n))
        g_pos = float(self.npos.sum() / max(1.0, float(n.sum())))
        g_abs = float(self.sumabs.sum() / max(1.0, float(n.sum())))
        sign = torch.where(pos_frac > 0.5, 1.0, -1.0)
        sign = torch.where(ok, sign, 1.0 if g_pos >= 0.5 else -1.0)
        # L2-optimal scale for a sign estimator whose cell accuracy is p:
        #   Δ̂ = (2p−1)·E|Δ|·ŝ   removes m²(2p−1)² of error energy per cell, so a
        # 56% cell still beats "do not touch", and the residual is exactly the
        # predictability ceiling (reported below, no test pair needed).
        base_mag = torch.where(ok, self.sumabs / n.clamp_min(1), torch.full_like(n, g_abs))
        shrink = torch.where(ok, (2 * pos_frac - 1).abs(), torch.zeros_like(n))
        mag = base_mag * shrink
        # ceiling: share of Σ‖Δ‖² that *any* assignment of these cells could
        # remove = Σ N·m²(2p−1)² / Σ‖Δ‖²  (m = mean|Δ| of the cell)
        e_delta = float(self.sum2.sum())
        ceiling = float((n * base_mag ** 2 * shrink ** 2).sum()) / max(1e-30, e_delta)
        return {"sign": sign, "mag": mag, "mag_raw": base_mag, "ok": ok,
                "ceiling": ceiling,
                "sum2": e_delta,
                "global_sign": 1.0 if g_pos >= 0.5 else -1.0,
                "global_abs": g_abs,
                "cells_used": int(ok.sum()), "cells_seen": SIZE}


def load_pair(base_repo: str, it_repo: str):
    s_base, s_it = find_shards(base_repo), find_shards(it_repo)
    mp_b, mp_i = tensor_map(s_base), tensor_map(s_it)
    handles = {s: safe_open(s, framework="pt") for s in set(mp_b.values()) | set(mp_i.values())}
    shared = sorted(set(mp_b) & set(mp_i))
    return {"mp_b": mp_b, "mp_i": mp_i, "h": handles, "shared": shared}


def fit(P: dict, limit: int = 0) -> dict:
    """Build the counting table from the small pair (uses θ_base of *that* pair)."""
    keys = [k for k in P["shared"] if role_of(k) != "other" or "embed" in k]
    keys = [k for k in keys if P["h"][P["mp_i"][k]].get_slice(k).get_shape() ==
            P["h"][P["mp_b"][k]].get_slice(k).get_shape()]
    if limit:
        keys = keys[:limit]
    nl = layer_count(keys)
    acc = Accum()
    per_tensor = []
    for k in keys:
        wit = P["h"][P["mp_i"][k]].get_tensor(k)
        wb = P["h"][P["mp_b"][k]].get_tensor(k)
        rms, cs = tensor_shape_stats(wit)
        role_i, depth_i = ROLES.index(role_of(k)), depth_index(k, nl)
        for _i, c in chunks(wit):
            f = c.float()
            q = torch.bucketize(f.abs() / rms, torch.tensor(Q_EDGES))
            sw = f >= 0
            rs = ((f.mean(1) >= 0)[:, None].expand(f.shape) if f.ndim == 2
                  else torch.zeros_like(sw))
            csi = (cs[None, :].expand(f.shape) if f.ndim == 2
                   else torch.zeros_like(sw))
            idx = encode(role_i, depth_i, sw, q, rs, csi)
            b = wb.float() if f.ndim < 2 else wb[_i:_i + f.shape[0]].float()
            d = f - b
            acc.add(idx, (d > 0).float(), d.abs())
        per_tensor.append({"key": k, "role": role_of(k), "numel": int(wit.numel())})
    est = acc.estimate()
    return {"acc": acc, "est": est, "keys": keys, "n_layers": nl,
            "tensors": per_tensor}


def evaluate(P: dict, est: dict, n_layers_fit: int, limit: int = 0,
             save: str = "", seed: int = 0) -> dict:
    """Apply the borrowed table to the large pair; score every variant against true Δ."""
    keys = [k for k in P["shared"] if role_of(k) != "other" or "embed" in k]
    if limit:
        keys = keys[:limit]
    nl = layer_count(keys)
    g = torch.Generator().manual_seed(seed)
    tot = {v: {"err2": 0.0, "correct": 0, "n": 0, "correct_ok": 0, "n_ok": 0} for v in
           ("table", "oracle_sign", "shuffled_sign", "sign_wit", "neg_sign_wit",
            "plus_one")}
    base2 = delta2 = 0.0
    role_stats: dict[str, dict] = {}
    role_rows: list[dict] = []
    out_delta: dict[str, torch.Tensor] = {}
    rows = []
    for k in keys:
        wit = P["h"][P["mp_i"][k]].get_tensor(k)
        wb = P["h"][P["mp_b"][k]].get_tensor(k)
        if wit.shape != wb.shape:
            continue
        rms, cs = tensor_shape_stats(wit)
        role_i, depth_i = ROLES.index(role_of(k)), depth_index(k, nl)
        rs_st = role_stats.setdefault(role_of(k), {"err2": 0.0, "base2": 0.0,
                                                   "correct": 0, "n": 0})
        t = {v: {"err2": 0.0, "correct": 0, "n": 0, "correct_ok": 0, "n_ok": 0}
             for v in tot}
        tb2 = td2 = 0.0          # this tensor only: base energy / Δ energy
        keep = [] if save else None
        for _i, c in chunks(wit):
            f = c.float()
            q = torch.bucketize(f.abs() / rms, torch.tensor(Q_EDGES))
            sw = f >= 0
            rs = ((f.mean(1) >= 0)[:, None].expand(f.shape) if f.ndim == 2
                  else torch.zeros_like(sw))
            csi = (cs[None, :].expand(f.shape) if f.ndim == 2
                   else torch.zeros_like(sw))
            idx = encode(role_i, depth_i, sw, q, rs, csi).reshape(-1)
            b = wb[_i:_i + f.shape[0]].float() if f.ndim == 2 else wb.float()
            d = (f - b).reshape(-1)
            true_sign = torch.where(d >= 0, 1.0, -1.0)
            mag = est["mag"][idx]              # shrunk: L2-optimal for the table
            mag_raw = est["mag_raw"][idx]      # plain 1-bit analogue (mean |Δ|)
            variants = {
                "table": est["sign"][idx],
                "oracle_sign": true_sign,
                "shuffled_sign": est["sign"][idx][torch.randperm(idx.numel(), generator=g)],
                "sign_wit": torch.where(sw.reshape(-1), 1.0, -1.0),
                "neg_sign_wit": torch.where(sw.reshape(-1), -1.0, 1.0),
                "plus_one": torch.ones_like(true_sign),
            }
            for name, s in variants.items():
                e = float(((s * mag - d) ** 2).sum())
                if name != "table":      # controls keep the unshrunk scale
                    e = float(((s * mag_raw - d) ** 2).sum())
                t[name]["err2"] += e
                if name not in ("shuffled_sign",):
                    t[name]["correct"] += int((s == true_sign).sum())
                if name == "table":
                    okm = est["ok"][idx]
                    t[name].setdefault("correct_ok", 0)
                    t[name]["correct_ok"] += int(((s == true_sign) & okm).sum())
                    t[name].setdefault("n_ok", 0)
                    t[name]["n_ok"] += int(okm.sum())
                t[name]["n"] += d.numel()
            tb2 += float((b.reshape(-1).double() ** 2).sum())
            td2 += float((d.double() ** 2).sum())
            if save:
                keep.append((est["sign"][idx] * mag).reshape(f.shape).to(torch.float32))
        if save:
            out_delta[k] = torch.cat(keep, dim=0) if len(keep) > 1 else keep[0]
        base2, delta2 = base2 + tb2, delta2 + td2
        for name in tot:
            for fld in ("err2", "correct", "n", "correct_ok", "n_ok"):
                tot[name][fld] += t[name][fld]
        rs_st["err2"] += t["table"]["err2"]
        rs_st["base2"] += tb2
        rs_st["correct"] += t["table"]["correct"]
        rs_st["n"] += t["table"]["n"]
        rows.append({"key": k, "role": role_of(k),
                     "sign_acc": round(t["table"]["correct"] / max(1, t["table"]["n"]), 4),
                     "rel_w": round(math.sqrt(t["table"]["err2"] / max(1e-30, tb2)) * 100, 3),
                     "identity_rel_w": round(math.sqrt(td2 / max(1e-30, tb2)) * 100, 3),
                     "recovered": round((1 - t["table"]["err2"] / max(1e-30, td2)) * 100, 1)})

    for r, s in role_stats.items():
        res_roles = {"role": r, "rel_w": round(math.sqrt(s["err2"] / max(1e-30, s["base2"])) * 100, 3),
                     "sign_acc": round(s["correct"] / max(1, s["n"]), 4), "n": s["n"]}
        role_rows.append(res_roles)

    identity = math.sqrt(delta2 / base2) if base2 else float("nan")
    res = {"identity_rel_w": round(identity * 100, 3),
           "base2": base2, "delta2": delta2,
           "variants": {}, "roles": role_rows, "rows": rows}
    for name, v in tot.items():
        rel_w = math.sqrt(v["err2"] / base2) if base2 else float("nan")
        # share of Δ energy the estimator removes (1 - residual/original)
        share = 1.0 - (rel_w / identity) ** 2 if identity else float("nan")
        res["variants"][name] = {
            "rel_w": round(rel_w * 100, 3),
            "delta_energy_recovered": round(share * 100, 1),
            "sign_acc": round(v["correct"] / max(1, v["n"]), 4),
            "sign_acc_cells_ok": (round(v["correct_ok"] / v["n_ok"], 4)
                                 if v.get("n_ok") else None),
            "n": v["n"]}
    if save:
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
        torch.save(out_delta, save)
        res["saved_delta"] = save
    return res


def summarise(name: str, r: dict) -> str:
    v = r["variants"]
    L = [f"### {name}", "",
         f"identity (no edit) = **{r['identity_rel_w']:.2f}%** ‖Δ‖/‖θ_base‖", "",
         "| variant | rel err vs base | Δ energy recovered | sign accuracy |",
         "|---|---:|---:|---:|"]
    for k in ("table", "oracle_sign", "shuffled_sign", "sign_wit", "neg_sign_wit",
              "plus_one"):
        if k not in v:
            continue
        x = v[k]
        L.append(f"| `{k}` | {x['rel_w']:.2f}% | {x['delta_energy_recovered']:.1f}% | "
                 f"{x['sign_acc']*100:.2f}% |")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="qwen25_05", help=f"preset or 'base,it': {sorted(PAIRS)}")
    ap.add_argument("--test", default="qwen25_15")
    ap.add_argument("--out", default="ops/revert/out/sign_prior")
    ap.add_argument("--save", default="", help="write the table's Δ̂ for --test here (.pt)")
    ap.add_argument("--limit", type=int, default=0, help="first N tensors only (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    def parse(spec: str) -> tuple[str, str]:
        return PAIRS[spec] if spec in PAIRS else tuple(spec.split(",", 1))  # type: ignore[return-value]

    t0 = time.time()
    fit_base, fit_it = parse(args.fit)
    test_base, test_it = parse(args.test)
    print(f"fit  {fit_base} -> {fit_it}", flush=True)
    Pf = load_pair(fit_base, fit_it)
    F = fit(Pf, args.limit)
    print(f"  table cells used {F['est']['cells_used']}/{F['est']['cells_seen']}  "
          f"global |Δ| {F['est']['global_abs']:.3e}  "
          f"predictability ceiling {F['est']['ceiling']*100:.2f}% of ‖Δ‖²", flush=True)

    print(f"test {test_base} -> {test_it}", flush=True)
    Pt = load_pair(test_base, test_it)
    R = evaluate(Pt, F["est"], F["n_layers"], args.limit, args.save, args.seed)
    for k, x in R["variants"].items():
        print(f"  {k:14s} rel {x['rel_w']:6.2f}%  recovered {x['delta_energy_recovered']:5.1f}%  "
              f"sign {x['sign_acc']*100:5.2f}%", flush=True)

    out = {"fit": {"base": fit_base, "it": fit_it, "tensors": len(F["keys"]),
                   "cells_used": F["est"]["cells_used"]},
           "test": {"base": test_base, "it": test_it, "tensors": len(R["rows"])},
           "result": R, "elapsed_s": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(out, f, indent=1)

    md = [f"# Sign prior across scale — fit `{args.fit}` → test `{args.test}`", "",
          "Estimator: `Δ̂_i = ŝ_i · c(cell)`; `ŝ` from a counting table over θ_it features "
          "only, `c` = mean |Δ| of the *fit* pair per cell (role, depth, sign w, |w|/RMS bin, "
          "row-mean sign, col-mean sign). No gradient, no optimizer, no base of the test pair "
          "beyond scoring.", "",
          f"fit: {len(F['keys'])} tensors, {F['est']['cells_used']}/{F['est']['cells_seen']} "
          f"cells above the count floor.  **Predictability ceiling of this feature "
          f"set: {F['est']['ceiling']*100:.2f}% of ‖Δ‖²** — the share of Δ energy "
          f"the table removes given its own in-family cell accuracies `(2p−1)²·m²` "
          f"(a 1-bit Δ with the *true* sign removes 61%).", "",
          summarise(f"{args.test} (transfer)", R), "",
          f"_elapsed {out['elapsed_s']:.0f}s_", ""]
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"wrote {args.out}.json / .md")


if __name__ == "__main__":
    import traceback

    code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
