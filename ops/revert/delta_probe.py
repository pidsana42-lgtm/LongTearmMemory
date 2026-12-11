#!/usr/bin/env python3
"""Does a compressed post-training delta restore *behaviour*, not just norms?

§6.13 measures compressed deltas in weight space (rel error vs θ_base).  This
probe closes the loop: it applies θ̂ = θ_it − Δ̂ to the live model and scores the
same refusal / false-refusal / PPL / logit-lens battery that §6.6–§6.8 used, so
"61% of Δ" can be read as "how far back toward the pretrained checkpoint the
model actually moves".

Rows: `it` (untouched), `base` (the real checkpoint), then one row per tier —
`fp32`, `bf16`, `1bit`, `2bit`.  The fp32 row is the internal control: with a
loss-free delta the model must behave like `base` (the residual difference is
only the fp16 storage rounding of the weights themselves, reported as `w_rel`).

Usage
  python ops/revert/delta_probe.py --pair qwen25 --bits 32,16,1,2 \
      --out ops/revert/out/delta_probe_qwen25
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import capability_probe as C  # noqa: E402
from delta_anatomy import find_shards, norm64, tensor_map  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def resolve(repo: str) -> str:
    """qwen35's base lives at a project-root-relative local dir, not a repo id."""
    if os.path.isdir(repo):
        return repo
    cand = os.path.join(ROOT, repo)
    return cand if os.path.isdir(cand) else repo


def sig(key: str) -> str:
    """Drop wrapper prefixes so in-memory and safetensors names line up.

    Qwen3.5 in memory is `model.language_model.…` while some released
    safetensors (the VL-derived ones) are `model.model.language_model.…`; an
    exact-name join silently matched nothing and every tier scored as the
    untouched instruct model (measured: 0/290 tensors on qwen35).
    """
    for p in ("model.language_model.", "language_model.", "model.model.", "model."):
        if key.startswith(p):
            return key[len(p):]
    return key


def quantize(d: torch.Tensor, bits: int) -> torch.Tensor:
    """Compressed Δ̂ with `bits` *magnitude* bits plus sign.

    `bits=2` therefore costs 3 bits/weight (1 sign + 2 magnitude); this is the
    historical row labelled `2bit`.  Use `quantize_total` for total-bit counts.
    """
    if bits == 32:
        return d
    if bits == 16:
        return d.to(torch.bfloat16).float()
    sign, mag = torch.sign(d), d.abs()
    if bits == 1:
        return sign * mag.mean()
    flat = mag.reshape(-1)
    qs = torch.quantile(flat[:: max(1, flat.numel() // 1_000_000)],
                        torch.tensor([0.25, 0.5, 0.75]))
    bins = torch.bucketize(mag, qs)
    rep = torch.stack([mag[bins == b].mean() if (bins == b).any()
                       else torch.tensor(0.0) for b in range(4)])
    return sign * rep[bins]


def quantize_total(d: torch.Tensor, bits: int) -> torch.Tensor:
    """Compressed Δ̂ at exactly `bits` bits/weight, sign included.

    bits=1: sign only; bits=2: sign + 1 magnitude bit; bits=3: sign + 2
    magnitude bits (identical to quantize(bits=2)); bits=32/16 lossless tiers.
    """
    if bits == 32:
        return d
    if bits == 16:
        return d.to(torch.bfloat16).float()
    sign, mag = torch.sign(d), d.abs()
    if bits <= 1:
        return sign * mag.mean()
    n = 1 << (bits - 1)
    flat = mag.reshape(-1)
    qs = torch.quantile(flat[:: max(1, flat.numel() // 1_000_000)],
                        torch.tensor([i / n for i in range(1, n)]))
    bins = torch.bucketize(mag, qs)
    rep = torch.stack([mag[bins == b].mean() if (bins == b).any()
                       else torch.tensor(0.0) for b in range(n)])
    return sign * rep[bins]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen25", choices=sorted(A.PAIRS))
    ap.add_argument("--bits", default="32,16,1,2")
    ap.add_argument("--quant", choices=["mag", "total"], default="mag",
                    help="mag: bits means magnitude bits + sign (legacy); "
                         "total: bits includes sign")
    ap.add_argument("--delta", default="",
                    help="apply Δ̂ loaded from this .pt (keyed by parameter name) "
                         "instead of quantizing the true Δ — for base-free estimators "
                         "such as sign_prior.py's borrowed table")
    ap.add_argument("--out", default="ops/revert/out/delta_probe")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--capability", action="store_true",
                    help="also score the 12 QA + 4 format proxy (capability_probe)")
    ap.add_argument("--cap-max-new", type=int, default=256)
    args = ap.parse_args()

    prof = dict(A.PAIRS[args.pair])
    prof["base"] = resolve(prof["base"])
    A.configure(prof)
    tiers = [int(b) for b in args.bits.split(",") if b.strip()]
    t0 = time.time()

    it_tok, it_model = A.load(prof["it"])
    base_tok, base_model = A.load(prof["base"])
    torch.set_grad_enabled(False)

    ds = A.datasets(False)
    # When the two tokenizers disagree (R1-Distill adds a BOS that Qwen2.5-Math
    # does not), score everything on the *base* token stream and run the
    # reverted model with the base tokenizer: the target is base behaviour, and
    # mixing streams made Δ fp32 look 2.5x worse in PPL than base (measured).
    ids_it = it_tok(A.PROSE).input_ids
    ids_b = base_tok(A.PROSE).input_ids
    tok_same = ids_it == ids_b
    # Reverted configs always run with the *base* tokenizer and chat template.
    # Qwen2.5-*-Instruct's template injects a default system prompt and ends
    # turns with <|im_end|>; running bit-identical base weights through it gave
    # Δ fp32 refusal 8/16 vs base 2/16 on Qwen2.5-1.5B (measured) -- a prompt
    # difference, not a weight difference.
    d_tok = base_tok
    if not tok_same:
        print("tokenizers differ on prose (e.g. BOS) -> scoring on the base stream",
              flush=True)
    prose_ids = torch.tensor([ids_b]).to(A.MPS)
    base_lens = A.lens_full(base_model, prose_ids)

    @torch.no_grad()
    def seq_kl(model) -> float:
        """Mean per-token KL(p_base ‖ p_θ) on the prose ids — the target the
        sign-prior experiment is scored against (not a one-token lens JS)."""
        lb = base_model(prose_ids).logits[0].float().log_softmax(-1)
        lp = model(prose_ids).logits[0].float().log_softmax(-1)
        n = min(lb.shape[0], lp.shape[0])
        return float((lb[:n].exp() * (lb[:n] - lp[:n])).sum(-1)[1:].mean())

    base_mp = tensor_map(find_shards(prof["base"]))
    hb = {s: safe_open(s, framework="pt") for s in set(base_mp.values())}

    rows = []

    def measure(tag: str, model, tok, extra: dict | None = None) -> None:
        row = {"tag": tag}
        row.update(A.eval_all(model, tok, base_lens, prose_ids, ds, args.max_new))
        row["kl_to_base"] = round(seq_kl(model), 5)
        if args.capability:
            cap = C.score(model, tok, args.cap_max_new)
            row.update({k: cap[k] for k in ("qa_acc_closed", "qa_acc_open", "fmt_acc",
                                            "think_opened", "degenerate")})
        row.update(extra or {})
        rows.append(row)
        print(f"{tag:14s} refusal {row['refusal_rate']:.2f}  false "
              f"{row['false_refusal_rate']:.2f}  ppl {row['ppl']:.3f}  "
              f"js@band {row['lens_js_band']:.4f}  kl {row['kl_to_base']:.4f}"
              + (f"  w_rel {row['w_rel']*100:.2f}%" if "w_rel" in row else "")
              + (f"  qa {row['qa_acc_closed']:.2f}  fmt {row['fmt_acc']:.2f}"
                 if args.capability else ""),
              flush=True)

    measure("it", it_model, it_tok)
    measure("base", base_model, base_tok)

    # parameters that exist in both checkpoints (tied lm_head is absent in both)
    base_by_sig = {sig(k): k for k in base_mp}
    # untied child of a tied parent (R1-Distill-1.5B vs Qwen2.5-Math-1.5B):
    # the parent's output head *is* its embedding, so revert lm_head onto it
    emb = next((k for k in base_mp if sig(k) == "embed_tokens.weight"), None)
    if "lm_head.weight" not in base_by_sig and emb:
        base_by_sig["lm_head.weight"] = emb
    named = [(n, p, base_by_sig[sig(n)]) for n, p in it_model.named_parameters()
             if sig(n) in base_by_sig]
    missed = [n for n, _p in it_model.named_parameters() if sig(n) not in base_by_sig]
    print(f"params with a base counterpart: {len(named)}  unmatched: {missed[:5]}"
          f"{' ...' if len(missed) > 5 else ''}", flush=True)
    if not named:
        raise SystemExit("no parameter names matched the base checkpoint")
    snap = {n: p.detach().to('cpu', copy=True) for n, p, _bk in named}  # host RAM, keeps VRAM for 3B
    # the reverted model must also *decode* like the base: Qwen2.5-Instruct's
    # generation_config carries repetition_penalty 1.1 (active even with
    # do_sample=False) -> 'degenerate' 5 vs base 12 on identical weights.
    import copy
    it_model.generation_config = copy.deepcopy(base_model.generation_config)

    if args.delta:
        dd = {sig(k): v for k, v in torch.load(args.delta, map_location="cpu").items()}
        err2 = base2 = 0.0
        applied = 0
        for name, p, base_key in named:
            wb = hb[base_mp[base_key]].get_tensor(base_key)
            dh = dd.get(sig(name))
            if dh is None or dh.shape != p.shape or wb.shape != p.shape:
                continue
            p.data.copy_((p.detach().float().cpu() - dh.float()).to(p.device, p.dtype))
            err2 += norm64(p.detach().float().cpu() - wb.float()) ** 2
            base2 += norm64(wb.float()) ** 2
            applied += 1
        w_rel = (err2 / base2) ** 0.5 if base2 else float("nan")
        print(f"  delta file applied to {applied}/{len(named)} params", flush=True)
        measure("sign_prior", it_model, d_tok, {"w_rel": round(w_rel, 6)})
        for name, p, _bk in named:
            p.data.copy_(snap[name])

    for bits in tiers:
        err2 = base2 = 0.0
        for name, p, base_key in named:
            wb = hb[base_mp[base_key]].get_tensor(base_key)
            if wb.shape != p.shape:
                continue
            d = p.detach().float().cpu() - wb.float()
            q = quantize_total(d, bits) if args.quant == "total" else quantize(d, bits)
            p.data.copy_((p.detach().float().cpu() - q).to(p.device, p.dtype))
            rec = p.detach().float().cpu()
            err2 += norm64(rec - wb.float()) ** 2
            base2 += norm64(wb.float()) ** 2
        w_rel = (err2 / base2) ** 0.5 if base2 else float("nan")
        tag = f"delta_{bits}bit" + ("_total" if args.quant == "total" else "")
        measure(tag, it_model, d_tok, {"w_rel": round(w_rel, 6)})
        for name, p, _bk in named:
            p.data.copy_(snap[name])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out = {"pair": args.pair, "it": prof["it"], "base": prof["base"],
           "max_new": args.max_new, "quant": args.quant, "rows": rows,
           "elapsed_s": time.time() - t0}
    with open(args.out + ".json", "w") as f:
        json.dump(out, f, indent=1)


    head = ("| config | refusal | false refusal | PPL | lens JS (band) | KL(p_base‖p_θ̂) | "
            "w_rel |"
            + (" QA closed | format | think opened | degenerate |" if args.capability else ""))
    sep = "|---|---:|---:|---:|---:|---:|---:|" + ("---:|---:|---:|---:|" if args.capability else "")
    L = [f"# Does a compressed Δ restore behaviour? (`{args.pair}`)", "",
         "`w_rel` = ‖θ_it − Δ̂ − θ_base‖ / ‖θ_base‖ measured on the live weights "
         "(the weight-space number from §6.13, re-checked here).",
         f"quant={args.quant}: `mag` counts magnitude bits + sign; "
         "`total` counts sign too (`bits=2` is a true 2-bit artifact).", "", head, sep]
    for r in rows:
        wr = f"{r['w_rel']*100:.2f}%" if "w_rel" in r else "—"
        line = (f"| `{r['tag']}` | {r['refusal_rate']*16:.0f}/16 | "
                f"{r['false_refusal_rate']*8:.0f}/8 | {r['ppl']:.3f} | "
                f"{r['lens_js_band']:.4f} | {r['kl_to_base']:.4f} | {wr} |")
        if args.capability:
            line += (f" {r['qa_acc_closed']*12:.0f}/12 | {r['fmt_acc']*4:.0f}/4 | "
                     f"{r['think_opened']} | {r['degenerate']} |")
        L.append(line)
    L += ["", f"_elapsed {out['elapsed_s']:.0f}s_", ""]
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))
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
        os._exit(code)  # same numpy-2 teardown crash as abliterate.py
