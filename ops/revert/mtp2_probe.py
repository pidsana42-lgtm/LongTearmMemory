#!/usr/bin/env python3
"""MTP freeze check for DeepSeek-V3 / V3.1 and GLM-4.5-Air (2026-12-13), base read only to score.
For each (base, chat) pair: the MTP layer (last layer index) vs a reference trunk layer, same tensor names.
Experts: only experts 0 and 1 plus shared experts; embed_tokens and shared_head.head are skipped (huge).
Identity is on raw bytes (works for FP8 too); rel = ||chat - base|| / ||base|| on raw stored values (FP8 without
its block scale; the scale tensors are compared separately as tensors of their own).

  python mtp2_probe.py --out mtp2
"""
import argparse
import json
import re
import struct
import urllib.request

import numpy as np
import torch
from huggingface_hub import HfFileSystem

fs = HfFileSystem()
PAIRS = [("deepseek-ai/DeepSeek-V3-Base", "deepseek-ai/DeepSeek-V3", 61, 30),
         ("deepseek-ai/DeepSeek-V3.1-Base", "deepseek-ai/DeepSeek-V3.1", 61, 30),
         ("zai-org/GLM-4.5-Air-Base", "zai-org/GLM-4.5-Air", 46, 23)]
HDR = {}


def wmap(repo):
    u = f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json"
    return json.load(urllib.request.urlopen(u, timeout=60))["weight_map"]


def header(repo, f):
    if (repo, f) not in HDR:
        with fs.open(f"{repo}/{f}", "rb", block_size=1 << 20) as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            HDR[(repo, f)] = (n, json.loads(fh.read(n)))
    return HDR[(repo, f)]


def read(repo, f, k):
    for t in range(5):
        try:
            n, h = header(repo, f)
            m = h[k]
            s, e = m["data_offsets"]
            with fs.open(f"{repo}/{f}", "rb", block_size=1 << 24) as fh:
                fh.seek(8 + n + s)
                return fh.read(e - s), m["dtype"]
        except Exception as ex:  # noqa: BLE001
            print("retry", type(ex).__name__, flush=True)
    raise RuntimeError(k)


def vals(raw, dt):
    if dt == "BF16":
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).double()
    if dt == "F8_E4M3":
        return torch.frombuffer(bytearray(raw), dtype=torch.float8_e4m3fn).double()
    return torch.frombuffer(bytearray(raw), dtype={"F32": torch.float32, "F16": torch.float16}[dt]).double()


def keep(name):
    if "embed_tokens" in name or "shared_head.head" in name:
        return False
    m = re.search(r"experts\.(\d+)\.", name)
    return m is None or int(m.group(1)) < 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = []
    for base, chat, L, R in PAIRS:
        wb, wc = wmap(base), wmap(chat)
        for grp, layer in (("mtp", L), ("trunk_ref", R)):
            names = sorted(k for k in wb if f"layers.{layer}." in k and keep(k) and k in wc)
            for k in names:
                rb, db = read(base, wb[k], k)
                rc, dc = read(chat, wc[k], k)
                ident = float(np.mean(np.frombuffer(rb, np.uint8) == np.frombuffer(rc, np.uint8))) if len(rb) == len(rc) else float("nan")
                xb, xc = vals(rb, db), vals(rc, dc)
                rel = float((xc - xb).norm() / (xb.norm() + 1e-30))
                full = rb == rc
                res.append({"pair": chat, "group": grp, "tensor": k, "dtype": db, "numel": xb.numel(), "rel": rel,
                            "byte_ident": ident, "identical": bool(full)})
                print(f"{chat:28s} {grp:9s} {k[:62]:62s} {db:8s} rel {rel:.4%} identical {full}", flush=True)
                json.dump(res, open(a.out + ".json", "w"), indent=1)
    md = ["# MTP layer vs trunk layer, chat release vs its base (base read only to score)", "",
          "| chat release | group | tensors | fully identical | weighted rel ‖Δ‖/‖W‖ |", "|---|---|---:|---:|---:|"]
    for _, chat, _, _ in PAIRS:
        for grp in ("mtp", "trunk_ref"):
            rs = [r for r in res if r["pair"] == chat and r["group"] == grp and "scale_inv" not in r["tensor"]]
            if not rs:
                continue
            w = np.array([r["numel"] for r in rs], float)
            md.append(f"| {chat} | {grp} | {len(rs)} | {sum(r['identical'] for r in rs)} | "
                      f"{np.average([r['rel'] for r in rs], weights=w):.4%} |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
