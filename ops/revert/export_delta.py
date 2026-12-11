#!/usr/bin/env python3
"""Export a portable true-2-bit sign+1-magnitude Δ artifact.

The artifact stores θ̂ = θ_it − Δ̂, not θ_base.  Building it reads θ_base once;
applying it (`apply_delta.py`) needs only θ_it and the side file.  Codes are
packed 4 per byte: bit 0 = magnitude bucket (0/1), bit 1 = sign.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import delta_probe as D  # noqa: E402
from delta_anatomy import find_shards, norm64, tensor_map  # noqa: E402

FORMAT = "qwen_delta_totalbits_v1"


def pack_delta(d: torch.Tensor, bits: int = 2):
    """Return packed codes, reps, reconstructed rec, and per-tensor stats."""
    if bits != 2:
        raise ValueError("this exporter implements total_bits=2 only")
    sign, mag = torch.sign(d), d.abs()
    flat = mag.reshape(-1)
    qs = torch.quantile(flat[:: max(1, flat.numel() // 1_000_000)],
                        torch.tensor([0.5]))
    bins = torch.bucketize(mag, qs)
    reps = torch.stack([mag[bins == b].mean() if (bins == b).any()
                        else torch.tensor(0.0) for b in range(2)]).float()
    codes = (bins.to(torch.uint8) & 1) | ((d < 0).to(torch.uint8) << 1)
    codes = codes.reshape(-1)
    numel = codes.numel()
    pad = (-numel) % 4
    if pad:
        codes = torch.cat([codes, torch.zeros(pad, dtype=torch.uint8)])
    p = codes.reshape(-1, 4).to(torch.int64)
    packed = (p[:, 0] | (p[:, 1] << 2) | (p[:, 2] << 4) | (p[:, 3] << 6))
    rec = unpack_delta(packed, numel, d.shape, reps)
    return packed.to(torch.uint8), reps, rec, numel


def unpack_delta(packed: torch.Tensor, numel: int, shape, reps: torch.Tensor):
    b = packed.to(torch.int64)
    codes = torch.stack([(b >> 0) & 3, (b >> 2) & 3,
                         (b >> 4) & 3, (b >> 6) & 3], dim=1).reshape(-1)[:numel]
    sign = torch.where((codes & 2) != 0, -1.0, 1.0)
    rec = sign * reps[(codes & 1).long()]
    return rec.reshape(shape)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen35", choices=sorted(A.PAIRS))
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--out", default="ops/revert/out/qwen35_08b_delta_total2bit")
    args = ap.parse_args()

    prof = dict(A.PAIRS[args.pair])
    prof["base"] = D.resolve(prof["base"])
    A.configure(prof)
    t0 = time.time()
    A.log(f"loading IT weights {prof['it']}")
    it_tok, it_model = A.load(prof["it"])
    torch.set_grad_enabled(False)
    base_tok = AutoTokenizer.from_pretrained(prof["base"])
    base_gc = GenerationConfig.from_model_config(
        AutoConfig.from_pretrained(prof["base"]))

    base_mp = tensor_map(find_shards(prof["base"]))
    hb = {s: safe_open(s, framework="pt") for s in set(base_mp.values())}
    base_by_sig = {D.sig(k): k for k in base_mp}
    named = [(n, p, base_by_sig[D.sig(n)]) for n, p in it_model.named_parameters()
             if D.sig(n) in base_by_sig]
    A.log(f"params matched {len(named)}; base params {len(base_mp)}")
    if not named:
        raise SystemExit("no parameter names matched the base checkpoint")

    tensors = {}
    err2 = base2 = 0.0
    n_params = 0
    packed_bytes = 0
    for i, (name, p, base_key) in enumerate(named):
        wb = hb[base_mp[base_key]].get_tensor(base_key)
        if wb.shape != p.shape:
            A.log(f"skip shape {name}: {tuple(p.shape)} vs {tuple(wb.shape)}")
            continue
        d = p.detach().float().cpu() - wb.float()
        packed, reps, rec, numel = pack_delta(d, args.bits)
        e = norm64(d - rec)
        err2 += e * e
        base2 += norm64(wb.float()) ** 2
        n_params += numel
        packed_bytes += packed.numel()
        tensors[name] = {
            "shape": list(d.shape),
            "numel": numel,
            "reps": reps,
            "packed": packed,
        }
        if (i + 1) % 40 == 0 or i == 0 or i + 1 == len(named):
            A.log(f"packed {i + 1}/{len(named)} {name} {tuple(d.shape)}")
    w_rel = (err2 / base2) ** 0.5 if base2 else float("nan")

    meta = {
        "format": FORMAT,
        "bits": args.bits,
        "quantizer": "sign + 1 magnitude bit (2 bits total)",
        "pair": args.pair,
        "it": prof["it"],
        "base": prof["base"],
        "w_rel": round(w_rel, 6),
        "n_params": n_params,
        "packed_bytes": packed_bytes,
        "tensor_count": len(tensors),
        "tokenizer": {
            "chat_template": base_tok.chat_template,
            "eos_token": base_tok.eos_token,
            "eos_token_id": base_tok.eos_token_id,
            "pad_token": base_tok.pad_token,
            "pad_token_id": base_tok.pad_token_id,
            "generation_config": base_gc.to_dict(),
        },
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"meta": meta, "tensors": tensors}, args.out + ".pt")
    side = {k: meta[k] for k in ("format", "bits", "quantizer", "pair", "it",
                                 "base", "w_rel", "n_params", "packed_bytes",
                                 "tensor_count", "tokenizer")}
    side["tensors"] = {n: {"shape": t["shape"], "numel": t["numel"]}
                       for n, t in tensors.items()}
    with open(args.out + ".json", "w") as f:
        json.dump(side, f, indent=1)
    A.log(f"wrote {args.out}.pt  w_rel {w_rel*100:.2f}%  "
          f"packed {packed_bytes/2**20:.1f} MiB  params {n_params:,}")
    sys.stdout.flush()
    os._exit(0)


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
