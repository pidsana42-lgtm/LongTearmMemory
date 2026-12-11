#!/usr/bin/env python3
"""Held-out root-finding test (see HELDOUT_PREREG.md): build a release set, then run mother_compare.

  python ops/revert/heldout_build.py --tag Meta-Llama-3.2-1B --hub-base meta-llama/Llama-3.2-1B \
      --base unsloth/Llama-3.2-1B --it unsloth/Llama-3.2-1B-Instruct --out out/heldout_llama
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from huggingface_hub import HfApi, HfFileSystem, list_repo_files

fs = HfFileSystem()
QUANT = re.compile(r"(4bit|8bit|gguf|mlx|bnb|awq|gptq|int4|int8|exl2|fp8|nf4)", re.I)


def norm(k):
    for pre in ("language_model.model.", "model."):
        if k.startswith(pre):
            return k[len(pre):]
    return k


def retry(fn, *a, tries=8):
    import time
    for t in range(tries):
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001
            if "429" not in str(e) or t == tries - 1:
                raise
            time.sleep(60)


def headers(repo):
    return retry(_headers, repo)


def _headers(repo):
    out = []
    for f in [f for f in list_repo_files(repo) if f.endswith(".safetensors")]:
        with fs.open(f"{repo}/{f}", "rb", block_size=1 << 16) as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            out.append((f, n, json.loads(fh.read(n))))
    return out


def read(repo, probes):
    got = {}
    for f, n, hdr in headers(repo):
        for k, m in hdr.items():
            kk = norm(k)
            if kk not in probes or m.get("dtype") not in ("BF16", "F16", "F32"):
                continue
            s, e = m["data_offsets"]
            with fs.open(f"{repo}/{f}", "rb", block_size=1 << 20) as fh:
                fh.seek(8 + n + s)
                raw = fh.read(e - s)
            if m["dtype"] == "BF16":
                a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                a = np.frombuffer(raw, np.float16 if m["dtype"] == "F16" else np.float32).astype(np.float32)
            got[kk] = a
    return np.concatenate([got[p] for p in probes]) if len(got) == len(probes) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub-base", required=True, help="base_model tag used on the Hub")
    ap.add_argument("--base", required=True, help="ungated copy of the base weights (ORACLE)")
    ap.add_argument("--it", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--top", type=int, default=150)
    ap.add_argument("--kmax", type=int, default=14)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    api = HfApi()
    total = api.model_info(a.base, expand=["safetensors"]).safetensors.total
    cands = []
    for m in api.list_models(filter=f"base_model:finetune:{a.hub_base}", sort="downloads", limit=1000,
                             expand=["safetensors", "downloads"]):
        st = getattr(m, "safetensors", None)
        if st and st.total == total and not QUANT.search(m.id) and m.id not in (a.base, a.it):
            cands.append((m.id, m.downloads or 0))
        if len(cands) >= a.top:
            break
    print(len(cands), "candidates with the exact parameter count", flush=True)
    keys = [norm(k) for _, _, h in headers(a.base) for k in h if k != "__metadata__"]
    L = max(int(m.group(1)) for k in keys for m in [re.match(r"layers\.(\d+)\.", k)] if m) + 1
    probes = [f"layers.{l}.self_attn.q_proj.weight" for l in (L // 4, L // 2, 3 * L // 4)] + ["norm.weight"]
    vb, vi = read(a.base, probes), read(a.it, probes)
    nb = float(np.linalg.norm(vb))

    def one(c):
        try:
            return c, read(c[0], probes)
        except Exception:  # noqa: BLE001
            return c, None

    rows = []
    with ThreadPoolExecutor(4) as ex:
        for (r, dl), v in ex.map(one, cands):
            if v is None or v.shape != vb.shape:
                continue
            rows.append({"repo": r, "dl": dl, "rel_base": float(np.linalg.norm(v - vb)) / nb,
                         "rel_it": float(np.linalg.norm(v - vi)) / nb, "v": v})
    print(len(rows), "readable", flush=True)
    heavy = [r for r in rows if r["rel_base"] >= 0.02 and r["rel_it"] > r["rel_base"]]
    heavy.sort(key=lambda r: -r["dl"])
    keep = []
    for r in heavy:
        if all(np.linalg.norm(r["v"] - k["v"]) / nb >= 0.005 for k in keep):
            keep.append(r)
        if len(keep) >= a.kmax:
            break
    stats = {"candidates": len(cands), "readable": len(rows),
             "it_chain": sum(r["rel_it"] <= r["rel_base"] for r in rows),
             "near_base": sum(r["rel_base"] < 0.02 and r["rel_it"] > r["rel_base"] for r in rows),
             "heavy": len(heavy), "kept": [(k["repo"], round(100 * k["rel_base"], 2)) for k in keep]}
    print(json.dumps(stats, indent=1), flush=True)
    rel = [a.it] + [k["repo"] for k in keep]
    open(a.out + "_releases.txt", "w").write("\n".join(rel) + "\n")
    json.dump(stats, open(a.out + "_screen.json", "w"), indent=1)
    if len(rel) < 4:
        open(a.out + ".md", "w").write(f"# {a.tag}: only {len(rel)} releases, not evaluated\n")
        return
    import time
    time.sleep(310)  # let the anonymous Hub API window reset before full downloads
    rc = subprocess.run([sys.executable, "mother_compare.py", "--base", a.base, "--models", a.out + "_releases.txt",
                         "--out", a.out], check=False).returncode
    with open(a.out + ".md", "a") as f:
        f.write(f"\n\nScreen: {json.dumps({k: v for k, v in stats.items() if k != 'kept'})}\n\nrc={rc}\n")


if __name__ == "__main__":
    main()
