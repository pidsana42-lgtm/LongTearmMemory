#!/usr/bin/env python3
"""Anatomy of the post-training delta  Δ = θ_instruct − θ_base.

Answers, with numbers, the three questions the reversal program depends on:

  1. How big is Δ relative to θ, and which tensors actually carry it?
     (energy share, not parameter count — Δ is not spread evenly)
  2. What rank does Δ have?  For every 2-D tensor we compute the exact
     energy captured by a rank-r truncation, i.e. the ceiling for any
     LoRA / low-rank recovery probe.  This is the load-bearing number.
  3. Is the arithmetic exact?  Round-trip (θ_base + Δ) − Δ must reproduce
     θ_base bit-for-bit in the release dtype; if it does not, the pipeline
     is broken (fp32 master weights, tied embeddings, renamed keys).

Usage
  python ops/revert/delta_anatomy.py \
      --base Qwen/Qwen3.5-0.8B-Base \
      --it   Qwen/Qwen3.5-0.8B \
      --out  ops/revert/out/qwen35_08b

Writes <out>.json (machine) and <out>.md (tables).  Runs on CPU.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import struct
import time
from collections import defaultdict

import torch
from safetensors import safe_open

RANKS = (1, 2, 4, 8, 16, 32, 64, 128)


# ---------------------------------------------------------------- utilities

def find_shards(repo: str) -> list[str]:
    """Resolve a HF repo id or a local dir to its safetensors shards."""
    if os.path.isdir(repo):
        d = repo
    else:
        from huggingface_hub import snapshot_download
        d = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])
    files = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
    if not files:
        raise SystemExit(f"no .safetensors in {d}")
    return [os.path.join(d, f) for f in files]


class ShardStream:
    """Disk-bounded access to a sharded HF repo (for 7B+ pairs on a full disk).

    Reads only the index json, downloads a shard the first time a key needs
    it (into a scratch dir, not the HF cache) and deletes it as soon as no
    remaining key lives in it.  Peak disk = the shards open at one moment.
    """

    def __init__(self, repo: str, scratch: str):
        from huggingface_hub import hf_hub_download
        self.repo, self.dl = repo, hf_hub_download
        self.dir = os.path.join(scratch, repo.replace("/", "__"))
        os.makedirs(self.dir, exist_ok=True)
        try:
            idx = hf_hub_download(repo, "model.safetensors.index.json")
            with open(idx) as f:
                self.map = json.load(f)["weight_map"]
        except Exception:  # single-file repo
            try:
                fn = hf_hub_download(repo, "model.safetensors", local_files_only=True)
            except Exception:
                fn = hf_hub_download(repo, "model.safetensors", local_dir=self.dir)
            with safe_open(fn, framework="pt") as f:
                self.map = {k: "model.safetensors" for k in f.keys()}
        self.left = defaultdict(int)
        self.h: dict[str, object] = {}
        self.cached: set[str] = set()

    def plan(self, keys: list[str]) -> None:
        for k in keys:
            self.left[self.map[k]] += 1

    def get(self, key: str) -> torch.Tensor:
        fn = self.map[key]
        if fn not in self.h:
            try:  # already in the HF cache: read it there, never delete it
                path = self.dl(self.repo, fn, local_files_only=True)
                self.cached.add(fn)
            except Exception:
                import shutil
                free = shutil.disk_usage(self.dir).free / 2**30
                if free < 7:  # a 7B shard is ~4 GiB; keep headroom for the OS
                    raise SystemExit(f"[stream] only {free:.1f} GiB free, stopping before {fn}")
                path = self.dl(self.repo, fn, local_dir=self.dir)
            print(f"  [stream] opened {self.repo}/{fn}", flush=True)
            self.h[fn] = safe_open(path, framework="pt")
        t = self.h[fn].get_tensor(key).clone()
        self.left[fn] -= 1
        if self.left[fn] == 0:
            del self.h[fn]
            if fn in self.cached:
                return t
            try:
                os.remove(os.path.join(self.dir, fn))
                print(f"  [stream] freed {self.repo}/{fn}", flush=True)
            except OSError:
                pass
        return t


class RemoteShard:
    """Read tensors straight out of the HF repo with byte-range requests.

    Zero disk: nothing is cached, so a 7B pair can be analysed on a full
    machine.  Peak memory is the two tensors currently being subtracted.
    """

    DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16",
              "BF16": "bfloat16", "I64": "int64", "I32": "int32",
              "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool"}

    def __init__(self, repo: str):
        from huggingface_hub import HfFileSystem, hf_hub_download
        self.repo = repo
        self.fs = HfFileSystem()
        try:
            idx = hf_hub_download(repo, "model.safetensors.index.json")
            with open(idx) as f:
                self.map = json.load(f)["weight_map"]
        except Exception:  # single-file repo
            self.map = self._scan_single(repo)
        self.hdr: dict[str, dict] = {}
        self.bytes = 0

    def _scan_single(self, repo: str) -> dict[str, str]:
        hdr = self._header("model.safetensors")
        return {k: "model.safetensors" for k in hdr}

    def _header(self, fn: str) -> dict:
        if fn not in self.hdr:
            from huggingface_hub import HfFileSystem  # noqa: F401
            with self.fs.open(f"{self.repo}/{fn}", "rb", block_size=1 << 22) as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.hdr[fn] = json.loads(f.read(n))
            print(f"  [remote] header {self.repo}/{fn}: "
                  f"{len(self.hdr[fn])} tensors", flush=True)
        return self.hdr[fn]

    def get(self, key: str):
        fn = self.map[key]
        meta = self._header(fn)[key]
        off, end = meta["data_offsets"]
        raw = bytearray()
        with self.fs.open(f"{self.repo}/{fn}", "rb", block_size=1 << 22) as f:
            f.seek(8 + off)
            while len(raw) < end - off:
                chunk = f.read(end - off - len(raw))
                if not chunk:
                    raise RuntimeError(f"short read on {key}: "
                                       f"{len(raw)}/{end - off} bytes")
                raw += chunk
        self.bytes += len(raw)
        t = torch.frombuffer(bytearray(raw), dtype=getattr(
            torch, self.DTYPES[meta["dtype"]])).clone()
        return t.reshape(meta["shape"])


def tensor_map(shards: list[str]) -> dict[str, str]:
    m = {}
    for s in shards:
        with safe_open(s, framework="pt") as f:
            for k in f.keys():
                m[k] = s
    return m


def norm64(t: torch.Tensor, chunk: int = 1 << 22) -> float:
    """Frobenius norm with float64 accumulation, in chunks.

    torch's float32 .norm() on CPU accumulates in float32 and under-reports on
    large tensors — measured 283.8 against a true 314.1 on a 248320×1024
    embedding, a 10% error that is big enough to invent a cosine above 1 and to
    distort every relative-norm number in a report.
    """
    a = t.reshape(-1)
    acc = 0.0
    for i in range(0, a.numel(), chunk):
        seg = a[i:i + chunk].to(torch.float64)
        acc += float((seg * seg).sum())
    return math.sqrt(acc)


def dot64(a: torch.Tensor, b: torch.Tensor, chunk: int = 1 << 22) -> float:
    """Inner product with float64 accumulation, in chunks."""
    x = a.reshape(-1)
    y = b.reshape(-1)
    acc = 0.0
    for i in range(0, x.numel(), chunk):
        acc += float((x[i:i + chunk].to(torch.float64) * y[i:i + chunk].to(torch.float64)).sum())
    return acc


def role_of(key: str) -> str:
    """Coarse module role, architecture-aware for Qwen3.5 (hybrid linear attn)."""
    if key.startswith("model.visual."):
        return "visual"
    if key.startswith("mtp."):
        return "mtp"
    if key.endswith("embed_tokens.weight"):
        return "embed"
    if key == "lm_head.weight":
        return "lm_head"
    if ".linear_attn." in key:
        tail = key.split(".linear_attn.")[1]
        return "lin_attn/" + tail.rsplit(".", 1)[0]
    if ".self_attn." in key:
        tail = key.split(".self_attn.")[1]
        name = tail.rsplit(".", 1)[0]
        # collapse q_norm/k_norm into their projections' family
        return "attn/" + name
    if ".mlp." in key:
        return "mlp/" + key.split(".mlp.")[1].rsplit(".", 1)[0]
    if "layernorm" in key or key.endswith("model.language_model.norm.weight"):
        return "norm"
    return "other"


def layer_of(key: str) -> str:
    m = re.search(r"layers\.(\d+)\.", key)
    if m:
        return f"L{int(m.group(1)):02d}"
    if key.startswith("model.visual."):
        return "visual"
    if key.startswith("mtp."):
        return "mtp"
    return "global"


def spectrum_stats(w: torch.Tensor) -> dict:
    """Exact singular-value statistics of a 2-D delta, via the Gram matrix.

    sv²(A) = eig(AAᵀ) or eig(AᵀA) (whichever is smaller).  This gives the
    full spectrum exactly, so the rank-r energy curve costs nothing extra.
    """
    a = w.reshape(w.shape[0], -1).to(torch.float32)
    g = (a.T @ a if a.shape[0] > a.shape[1] else a @ a.T).to(torch.float64)
    ev = torch.linalg.eigvalsh(g).clamp_min_(0.0)
    sv2 = ev.flip(0)  # descending
    total = float(sv2.sum())
    if total <= 0.0:
        return {"rank": 0, "energy_at_rank": {}, "stable_rank": 0.0,
                "eff_rank": 0.0, "top_sv_share": 0.0}
    cum = torch.cumsum(sv2, 0) / total
    curve = {str(r): float(cum[min(r, len(cum)) - 1]) for r in RANKS}
    top = float(sv2[0] / total)
    stable = 1.0 / top  # ||A||_F² / ||A||₂²
    p = (sv2 / total).clamp_min(1e-300)
    eff = float(torch.exp(-(p * p.log()).sum()))
    return {"rank": int((sv2 > 0).sum()), "energy_at_rank": curve,
            "stable_rank": stable, "eff_rank": eff, "top_sv_share": top}


def sparsity(w: torch.Tensor, mass: float = 0.95, chunk: int = 1 << 22) -> float:
    """Fraction of elements holding `mass` of the delta's squared norm.

    The original float64 sort of a 400M-element embedding delta allocates
    ~6 GiB (value plus sorted copy) and gets the process jetsam-killed on a
    16 GiB box.  One float32 buffer, made contiguous and sorted *in place*
    through its numpy view, costs a quarter of that and gives the same
    answer -- no second copy, no approximate threshold.
    """
    # must not alias w: .to(float32) is a no-op on a float32 input, so a
    # view of the caller's delta would be sorted in place under it.
    a = w.reshape(-1).to(torch.float32, copy=True)
    a.abs_()
    arr = a.numpy()
    arr.sort()  # in place, ascending

    tot = 0.0
    for i in range(0, a.numel(), chunk):
        seg = a[i:i + chunk].to(torch.float64)
        tot += float((seg * seg).sum())
    if tot <= 0.0:
        return 0.0

    need = mass * tot
    acc, n = 0.0, 0
    for start in range(a.numel(), 0, -chunk):
        seg = a[max(0, start - chunk):start].to(torch.float64)
        cs = torch.cumsum((seg * seg).flip(0), 0)
        if acc + float(cs[-1]) >= need:
            n += int(torch.searchsorted(cs, torch.tensor(need - acc))) + 1
            return n / a.numel()
        acc += float(cs[-1])
        n += seg.numel()
    return 1.0


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base/pre-post-training repo or dir")
    ap.add_argument("--it", required=True, help="instruct/post-trained repo or dir")
    ap.add_argument("--out", required=True, help="output prefix (no extension)")
    ap.add_argument("--top", type=int, default=25, help="rows in the top-tensor table")
    ap.add_argument("--stream", default="",
                    help="scratch dir: download shards one at a time and delete "
                         "them after use (disk-bounded, for 7B+ pairs)")
    ap.add_argument("--remote", action="store_true",
                    help="read tensors via HTTP range requests: no download, "
                         "no disk (works when the machine is full)")
    args = ap.parse_args()

    t0 = time.time()
    if args.remote:
        sb, si = RemoteShard(args.base), RemoteShard(args.it)
        base_mp, it_mp = sb.map, si.map
    elif args.stream:
        sb, si = ShardStream(args.base, args.stream), ShardStream(args.it, args.stream)
        base_mp, it_mp = sb.map, si.map
    else:
        base_mp = tensor_map(find_shards(args.base))
        it_mp = tensor_map(find_shards(args.it))

    only_b = sorted(set(base_mp) - set(it_mp))
    only_i = sorted(set(it_mp) - set(base_mp))
    shared = sorted(set(base_mp) & set(it_mp))
    print(f"shared tensors: {len(shared)}   only-base: {len(only_b)}   only-it: {len(only_i)}")
    if only_b or only_i:
        print("  (asymmetric key sets — these are skipped and reported, not silently dropped)")

    rows: list[dict] = []
    if args.remote:
        get_b, get_i = sb.get, si.get
    elif args.stream:
        # walk keys shard by shard so each file is opened once and freed early
        shared.sort(key=lambda k: (base_mp[k], it_mp[k], k))
        sb.plan(shared)
        si.plan(shared)
        get_b, get_i = sb.get, si.get
    else:
        handles = {s: safe_open(s, framework="pt") for s in set(base_mp.values())}
        it_handles = {s: safe_open(s, framework="pt") for s in set(it_mp.values())}
        get_b = lambda k: handles[base_mp[k]].get_tensor(k)  # noqa: E731
        get_i = lambda k: it_handles[it_mp[k]].get_tensor(k)  # noqa: E731

    base_energy_total = 0.0
    delta_energy_total = 0.0
    rank_curve_agg: dict[str, float] = defaultdict(float)
    worst_roundtrip = (0, "")

    for i, key in enumerate(shared, 1):
        wb = get_b(key)
        wi = get_i(key)
        if wb.shape != wi.shape:
            if wb.ndim == 2 and wb.shape[1] == wi.shape[1]:
                # vocabulary resized (added special tokens): compare shared rows
                n = min(wb.shape[0], wi.shape[0])
                print(f"  VOCAB RESIZE {key}: {tuple(wb.shape)} vs {tuple(wi.shape)} -> first {n} rows")
                wb, wi = wb[:n], wi[:n]
            else:
                print(f"  SHAPE MISMATCH {key}: {tuple(wb.shape)} vs {tuple(wi.shape)}")
                continue
        dtype = wb.dtype
        nb = norm64(wb)
        # build the fp32 delta a row block at a time: a full float32 copy of
        # both weights plus the delta is ~5 GiB on a 3B embedding and gets the
        # process killed on a 16 GiB box.
        d = torch.empty(wb.shape, dtype=torch.float32)
        block = max(1, (1 << 22) // max(1, d[0].numel()))
        for j in range(0, wb.shape[0], block):
            d[j:j + block] = (wi[j:j + block].to(torch.float32)
                              - wb[j:j + block].to(torch.float32))
        nd = norm64(d)
        row = {
            "key": key, "role": role_of(key), "layer": layer_of(key),
            "shape": list(wb.shape), "dtype": str(dtype).replace("torch.", ""),
            "numel": wb.numel(),
            "base_norm": nb, "delta_norm": nd,
            "rel": nd / nb if nb > 0 else float("inf"),
            "delta_energy": nd * nd,
            "sparsity95": sparsity(d),
        }
        if d.ndim == 2 and min(d.shape) > 1:
            row.update(spectrum_stats(d))
        rows.append(row)
        base_energy_total += nb * nb
        delta_energy_total += nd * nd
        if "energy_at_rank" in row:
            for r, v in row["energy_at_rank"].items():
                rank_curve_agg[r] += v * nd * nd

        # exactness when the delta is *stored* in the release dtype (bf16),
        # i.e. the Alpaca-style weight-diff round-trip.  A non-zero count means
        # a published bf16 diff is lossy and cannot reproduce the base exactly.
        d_store = d.to(dtype)
        rt = (wb.to(torch.float32) + d_store.to(torch.float32)).to(dtype)
        bad = int((rt != wi).sum())
        if bad > worst_roundtrip[0]:
            worst_roundtrip = (bad, key)
        del wb, wi, d, d_store, rt
        if i % 20 == 0:
            gc.collect()
        if i % 50 == 0:
            print(f"  [{i}/{len(shared)}] {key}", flush=True)

    # ------------------------------------------------------------ aggregate
    by_role: dict[str, dict] = defaultdict(lambda: {"energy": 0.0, "base": 0.0, "n": 0})
    by_layer: dict[str, float] = defaultdict(float)
    for r in rows:
        a = by_role[r["role"]]
        a["energy"] += r["delta_energy"]
        a["base"] += r["base_norm"] ** 2
        a["n"] += 1
        by_layer[r["layer"]] += r["delta_energy"]

    def pct(x: float) -> float:
        return 100.0 * x / delta_energy_total if delta_energy_total else 0.0

    roles = sorted(
        ({"role": k, **v, "share": pct(v["energy"]),
          "rel": math.sqrt(v["energy"] / v["base"]) if v["base"] else float("inf")}
         for k, v in by_role.items()),
        key=lambda x: -x["share"])

    top_rows = sorted(rows, key=lambda r: -r["delta_energy"])[: args.top]

    # rank-energy curve on 2-D tensors only
    two_d_energy = sum(r["delta_energy"] for r in rows if "energy_at_rank" in r)
    curve = {r: (rank_curve_agg[r] / two_d_energy if two_d_energy else 0.0) for r in
             rank_curve_agg}

    summary = {
        "base": args.base, "it": args.it,
        "num_shared_tensors": len(shared),
        "only_base": only_b, "only_it": only_i,
        "params_shared": sum(r["numel"] for r in rows),
        "global_rel_delta": math.sqrt(delta_energy_total / base_energy_total)
        if base_energy_total else float("inf"),
        "delta_energy": delta_energy_total,
        "rank_energy_curve_2d": curve,
        "roundtrip_mismatch_max": {"count": worst_roundtrip[0], "key": worst_roundtrip[1]},
        "roles": roles,
        "layers": sorted(by_layer.items()),
        "top_tensors": top_rows,
        "all_tensors": rows,
        "elapsed_s": time.time() - t0,
    }

    outdir = os.path.dirname(args.out)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(summary, f, indent=1)

    # ------------------------------------------------------------ markdown
    L = []
    L.append(f"# Δ anatomy: `{args.it}` − `{args.base}`\n")
    L.append(f"- shared tensors: **{len(shared)}**, params: **{summary['params_shared']/1e6:.1f}M**")
    L.append(f"- global ‖Δ‖/‖θ_base‖: **{summary['global_rel_delta']*100:.2f}%**")
    L.append(f"- round-trip mismatch (worst tensor): **{worst_roundtrip[0]}** elements"
             + (f" in `{worst_roundtrip[1]}`" if worst_roundtrip[1] else ""))
    if only_b or only_i:
        L.append(f"- ⚠ asymmetric keys — only-base {len(only_b)}, only-it {len(only_i)}")
    L.append("\n## Where the delta lives (by module role)\n")
    L.append("| role | tensors | % of ‖Δ‖² | ‖Δ‖/‖W‖ |")
    L.append("|---|---:|---:|---:|")
    for r in roles:
        L.append(f"| `{r['role']}` | {r['n']} | {r['share']:.1f}% | {r['rel']*100:.2f}% |")
    L.append("\n## Rank-energy curve (2-D tensors)\n")
    L.append("Fraction of ‖Δ‖² captured by an exact rank-r truncation — the ceiling "
             "for any LoRA / low-rank recovery probe.\n")
    L.append("| r | " + " | ".join(str(r) for r in RANKS) + " |")
    L.append("|---|" + "---|" * len(RANKS))
    L.append("| energy | " + " | ".join(f"{100*curve.get(str(r), 0):.1f}%" for r in RANKS) + " |")
    L.append(f"\n## Top {args.top} tensors by ‖Δ‖²\n")
    L.append("| tensor | layer | % of ‖Δ‖² | ‖Δ‖/‖W‖ | eff. rank | sparsity@95% |")
    L.append("|---|---|---:|---:|---:|---:|")
    for r in top_rows:
        L.append(f"| `{r['key']}` | {r['layer']} | {pct(r['delta_energy']):.1f}% | "
                 f"{r['rel']*100:.2f}% | {r.get('eff_rank', 0):.1f} | {r['sparsity95']*100:.1f}% |")
    L.append("\n## Delta mass by layer\n")
    L.append("| layer | % of ‖Δ‖² |")
    L.append("|---|---:|")
    for k, v in sorted(by_layer.items()):
        L.append(f"| {k} | {pct(v):.1f}% |")
    L.append(f"\n_elapsed {summary['elapsed_s']:.1f}s_\n")

    with open(args.out + ".md", "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    print(f"\nwrote {args.out}.json / .md  in {summary['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
