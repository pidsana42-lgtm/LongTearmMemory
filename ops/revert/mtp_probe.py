#!/usr/bin/env python3
"""Does post-training leave the multi-token-prediction (MTP) head of a model untouched? (2026-12-13)

If a vendor post-trains only the main trunk, the MTP module shipped with the instruct release would still be the
pretrained one, a base leak like the untied-embedding rows of paper B section 4.7. MiMo-7B releases Base, SFT and
RL checkpoints, all with model.mtp_layers.*. We read only the needed tensors by HTTP range requests and compare
each release to the base (the base is read only to score) and the releases to each other (base-free).
Reference: a few main-trunk tensors at three depths.

  python mtp_probe.py --out mtp_mimo
"""
import argparse
import json

import numpy as np

from emb_probe import f32, retry
from heldout_build import fs, headers, norm

REPOS = {"base": "XiaomiMiMo/MiMo-7B-Base", "sft": "XiaomiMiMo/MiMo-7B-SFT", "rl": "XiaomiMiMo/MiMo-7B-RL"}
REF = ["layers.0.self_attn.q_proj.weight", "layers.0.mlp.down_proj.weight", "layers.17.self_attn.o_proj.weight",
       "layers.17.mlp.up_proj.weight", "layers.35.self_attn.v_proj.weight", "layers.35.mlp.gate_proj.weight",
       "layers.35.input_layernorm.weight", "norm.weight"]


def index(repo):
    out = {}
    for f, n, hdr in retry(headers, repo):
        for k, m in hdr.items():
            if k != "__metadata__":
                out[k] = (f, n, m)
    return out


def read(repo, ent):
    f, n, m = ent
    s, e = m["data_offsets"]

    def rd():
        with fs.open(f"{repo}/{f}", "rb", block_size=1 << 24) as fh:
            fh.seek(8 + n + s)
            return fh.read(e - s)
    dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[m["dtype"]]
    raw = np.frombuffer(retry(rd), dt).reshape(m["shape"])
    return raw, m["dtype"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    idx = {r: index(repo) for r, repo in REPOS.items()}
    keys = sorted(k for k in idx["base"] if "mtp" in k.lower())
    ref = [k for k in idx["base"] if any(norm(k).endswith(r) and "mtp" not in k for r in REF)]
    print(len(keys), "mtp tensors;", len(ref), "reference tensors", flush=True)
    rows = []
    for k in keys + sorted(ref):
        if not all(k in idx[r] for r in REPOS):
            print("missing in some release:", k, flush=True)
            continue
        raw = {r: read(REPOS[r], idx[r][k]) for r in REPOS}
        x = {r: f32(*raw[r]).astype(np.float64).ravel() for r in REPOS}
        b = x["base"]
        nb = np.linalg.norm(b) + 1e-30
        row = {"tensor": k, "mtp": "mtp" in k.lower(), "numel": int(b.size)}
        for r in ("sft", "rl"):
            d = x[r] - b
            row[f"rel_{r}"] = float(np.linalg.norm(d) / nb)
            row[f"ident_{r}"] = float((raw[r][0] == raw["base"][0]).mean())
        d1, d2 = x["sft"] - b, x["rl"] - b
        row["cos_dsft_drl"] = float(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-30))
        row["rel_rl_vs_sft"] = float(np.linalg.norm(x["rl"] - x["sft"]) / (np.linalg.norm(x["sft"]) + 1e-30))
        row["ident_rl_sft"] = float((raw["rl"][0] == raw["sft"][0]).mean())
        rows.append(row)
        print(f"{k}: rel sft {row['rel_sft']:.4%} rl {row['rel_rl']:.4%} | ident sft {row['ident_sft']:.1%} "
              f"rl {row['ident_rl']:.1%} | rl vs sft {row['rel_rl_vs_sft']:.4%} ident {row['ident_rl_sft']:.1%}",
              flush=True)
        json.dump(rows, open(a.out + ".json", "w"), indent=1)

    def agg(sel):
        rs = [r for r in rows if sel(r)]
        w = np.array([r["numel"] for r in rs], float)
        return {c: float(np.average([r[c] for r in rs], weights=w)) for c in
                ("rel_sft", "rel_rl", "ident_sft", "ident_rl", "rel_rl_vs_sft", "ident_rl_sft")}
    summ = {"mtp": agg(lambda r: r["mtp"]), "trunk_ref": agg(lambda r: not r["mtp"])}
    md = ["# MTP head vs main trunk: MiMo-7B Base / SFT / RL (base read only to score)", "",
          "| group | rel ‖SFT−Base‖ | rel ‖RL−Base‖ | bit-identical SFT/Base | RL/Base | rel ‖RL−SFT‖ | bit-identical RL/SFT |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for g, s in summ.items():
        md.append(f"| {g} | {s['rel_sft']:.3%} | {s['rel_rl']:.3%} | {s['ident_sft']:.1%} | {s['ident_rl']:.1%} | "
                  f"{s['rel_rl_vs_sft']:.3%} | {s['ident_rl_sft']:.1%} |")
    md += ["", "| tensor | rel SFT | rel RL | ident SFT | ident RL | rel RL−SFT |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| `{r['tensor']}` | {r['rel_sft']:.3%} | {r['rel_rl']:.3%} | {r['ident_sft']:.1%} | "
                  f"{r['ident_rl']:.1%} | {r['rel_rl_vs_sft']:.3%} |")
    json.dump({"rows": rows, "summary": summ}, open(a.out + ".json", "w"), indent=1)
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md[:5]), flush=True)


if __name__ == "__main__":
    main()
