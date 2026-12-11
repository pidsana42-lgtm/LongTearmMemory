#!/usr/bin/env python3
"""Screen many HF repos cheaply: read a few probe tensors by HTTP range (no full download).

For each repo: distance to the hidden base on the probe tensors (ORACLE, used only to apply the
scenario rule "a hidden base has no public near-copies") and to the instruct model (base-free
chain gate), plus a fingerprint for de-duplication.

  python ops/revert/hf_screen.py --cands hf_cands_q25_exact.txt --base Qwen/Qwen2.5-0.5B \
      --it Qwen/Qwen2.5-0.5B-Instruct --out out/hf_screen_q25
"""
from __future__ import annotations

import argparse
import json
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from huggingface_hub import HfFileSystem, list_repo_files

PROBES = ["layers.6.self_attn.q_proj.weight", "layers.12.mlp.down_proj.weight",
          "layers.20.mlp.up_proj.weight", "layers.3.self_attn.k_proj.bias", "norm.weight"]
DT = {"BF16": (2, "bf16"), "F16": (2, np.float16), "F32": (4, np.float32)}
fs = HfFileSystem()


def read_probes(repo):
    files = [f for f in list_repo_files(repo) if f.endswith(".safetensors")]
    out = {}
    for f in files:
        with fs.open(f"{repo}/{f}", "rb", block_size=1 << 20) as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
            for k, meta in hdr.items():
                kk = k[len("model."):] if k.startswith("model.") else k
                if kk not in PROBES or meta["dtype"] not in DT:
                    continue
                s, e = meta["data_offsets"]
                fh.seek(8 + n + s)
                raw = fh.read(e - s)
                size, t = DT[meta["dtype"]]
                if t == "bf16":
                    a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
                else:
                    a = np.frombuffer(raw, t).astype(np.float32)
                out[kk] = a
    return out if len(out) == len(PROBES) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--it", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cands = [l.strip() for l in open(a.cands) if l.strip()]
    b = read_probes(a.base)
    it = read_probes(a.it)
    vb = np.concatenate([b[k] for k in PROBES])
    vi = np.concatenate([it[k] for k in PROBES])
    nb = float(np.linalg.norm(vb))
    rows, vecs = {}, {}

    def one(r):
        try:
            p = read_probes(r)
            if p is None:
                return r, None, "missing probes"
            v = np.concatenate([p[k] for k in PROBES])
            return r, v, ""
        except Exception as e:  # noqa: BLE001
            return r, None, f"{type(e).__name__}: {str(e)[:80]}"

    with ThreadPoolExecutor(16) as ex:
        for i, (r, v, err) in enumerate(ex.map(one, cands)):
            if v is None:
                rows[r] = {"error": err}
            else:
                rows[r] = {"rel_base": float(np.linalg.norm(v - vb)) / nb,
                           "rel_it": float(np.linalg.norm(v - vi)) / nb}
                vecs[r] = v
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(cands)}", flush=True)
    names = list(vecs)
    V = np.stack([vecs[n] for n in names]) if names else np.zeros((0, len(vb)))
    # nearest other candidate (for duplicate / chain detection)
    for i, n in enumerate(names):
        d = np.linalg.norm(V - V[i], axis=1) / nb
        d[i] = np.inf
        j = int(np.argmin(d))
        rows[n]["nn"] = names[j]
        rows[n]["rel_nn"] = float(d[j])
    json.dump(rows, open(a.out + ".json", "w"), indent=1)
    ok = sorted((n for n in names), key=lambda n: -rows[n]["rel_base"])
    L = [f"# HF screen ({len(names)}/{len(cands)} readable), probe tensors {len(PROBES)}", "",
         "| repo | rel to base (oracle) | rel to instruct | nearest other | rel |", "|---|---:|---:|---|---:|"]
    for n in ok:
        r = rows[n]
        L.append(f"| `{n}` | {100*r['rel_base']:.2f}% | {100*r['rel_it']:.2f}% | `{r['nn']}` | {100*r['rel_nn']:.2f}% |")
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L[:40]), flush=True)


if __name__ == "__main__":
    main()
