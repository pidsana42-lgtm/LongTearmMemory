#!/usr/bin/env python3
"""Behaviour of a sibling-estimated base vs the true base (same probes as §6.15).

Rows: true base, official instruct, the estimate written by sibling_restore.py
(--save dir), and optionally a few single children.  Everything runs with the
base tokenizer / template / generation config, so differences are weights only.

  python ops/revert/sibling_eval.py --base Qwen/Qwen2.5-0.5B \
      --it Qwen/Qwen2.5-0.5B-Instruct --est out/sibling_qwen25_median \
      --children iamtatsuki05/Qwen2.5-Bi-EN-0.5B --out out/sibling_eval_qwen25
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import capability_probe as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--it", required=True)
    ap.add_argument("--est", required=True, help="dir with model.safetensors (no 'model.' prefix)")
    ap.add_argument("--label", default="sibling median estimate")
    ap.add_argument("--children", default="", help="comma list of extra repos to score")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--cap-max-new", type=int, default=256)
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    dt = torch.float32 if A.MPS == "cpu" else None  # fp16 matmul on CPU is slow
    tok, base = A.load(args.base, dtype=dt)
    ds = A.datasets(False)
    prose = tok(A.PROSE, return_tensors="pt").input_ids.to(A.MPS)
    base_lens = A.lens_full(base, prose)
    rows = []

    def measure(tag, model):
        r = {"tag": tag}
        r.update(A.eval_all(model, tok, base_lens, prose, ds, args.max_new))
        cap = C.score(model, tok, args.cap_max_new)
        r.update({k: cap[k] for k in ("qa_acc_closed", "fmt_acc", "degenerate")})
        rows.append(r)
        print(f"{tag:40s} refusal {r['refusal_rate']:.2f} ppl {r['ppl']:.3f} "
              f"js {r['lens_js_band']:.4f} qa {r['qa_acc_closed']:.2f} "
              f"fmt {r['fmt_acc']:.2f} degen {r['degenerate']}", flush=True)

    measure("base (truth)", base)
    gen = copy.deepcopy(base.generation_config)

    def swap_in(sd: dict, tag: str):
        own = base.state_dict()
        snap = {k: v.detach().to("cpu", copy=True) for k, v in own.items()}
        n = 0
        for k, v in own.items():
            kk = k[len("model."):] if k.startswith("model.") else k
            if kk in sd and sd[kk].shape == v.shape:
                v.copy_(sd[kk].to(v.device, v.dtype))
                n += 1
        print(f"  {tag}: loaded {n}/{len(own)} tensors", flush=True)
        measure(tag, base)
        for k, v in own.items():
            v.copy_(snap[k].to(v.device))

    _, it = A.load(args.it, dtype=dt)
    it.generation_config = gen
    measure("instruct (weights only)", it)
    del it

    swap_in(load_file(os.path.join(args.est, "model.safetensors")), args.label)

    from huggingface_hub import snapshot_download
    for repo in [r for r in args.children.split(",") if r]:
        d = snapshot_download(repo, allow_patterns=["*.safetensors"], local_files_only=True)
        sd = {}
        for f in os.listdir(d):
            if f.endswith(".safetensors"):
                for k, v in load_file(os.path.join(d, f)).items():
                    sd[k[len("model."):] if k.startswith("model.") else k] = v
        swap_in(sd, repo)

    json.dump(rows, open(args.out + ".json", "w"), indent=1)
    L = ["| model | refusal | PPL | lens JS | QA | format | degenerate |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['tag']} | {r['refusal_rate']*16:.0f}/16 | {r['ppl']:.3f} | "
                 f"{r['lens_js_band']:.4f} | {r['qa_acc_closed']*12:.0f}/12 | "
                 f"{r['fmt_acc']*4:.0f}/4 | {r['degenerate']} |")
    open(args.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
