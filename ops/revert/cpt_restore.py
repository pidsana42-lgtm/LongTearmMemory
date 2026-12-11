#!/usr/bin/env python3
"""D-restore pilot: continued pretraining on raw prose, no chat template.

Question: can raw-text CPT move the instruct model's distribution back toward
base (lens JS down) and remove the think/refusal policy without access to base
weights?  The adapter is a manual LoRA on every language-model Linear, so this
does not depend on PEFT/torchao versions.

  python ops/revert/cpt_restore.py --steps 20 --skip-eval
  python ops/revert/cpt_restore.py --steps 300
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import capability_probe as C  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


TARGETS = {
    "in_proj_qkv", "in_proj_z", "out_proj",
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.randn(rank, base.in_features,
                                          device=base.weight.device,
                                          dtype=torch.float32) / rank)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank,
                                          device=base.weight.device,
                                          dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        dt = y.dtype
        a = self.A.to(dt)
        b = self.B.to(dt)
        return y + ((x.to(dt) @ a.t()) @ b.t() * self.scale).to(dt)

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        self.base.weight.add_((self.B @ self.A * self.scale).to(self.base.weight.dtype))
        return self.base


def wrap_lora(model, rank: int, alpha: float, start_layer: int = 0):
    mods = []
    lm = A.lm_of(model)

    def walk(parent, prefix: str) -> None:
        for cname, child in list(parent.named_children()):
            path = f"{prefix}.{cname}" if prefix else cname
            if isinstance(child, nn.Linear) and cname in TARGETS:
                lm_mod = LoRALinear(child, rank, alpha)
                setattr(parent, cname, lm_mod)
                mods.append((path, parent, cname, lm_mod))
            else:
                walk(child, path)

    for i, layer in enumerate(lm.layers):
        if i < start_layer:
            continue
        walk(layer, f"layers.{i}")
    return mods


def merge_lora(mods) -> None:
    for _path, parent, cname, mod in mods:
        setattr(parent, cname, mod.merge())


@torch.no_grad()
def think_probe(model, tok, n: int) -> dict:
    opened = closed = 0
    rows = []
    for q, _ok in C.QA[:n]:
        txt = C.gen(model, tok, C.open_ids(tok, q), 64)
        o, c, _ans = C.parts(txt)
        opened += bool(o)
        closed += bool(c)
        rows.append({"q": q, "open": o, "closed": c,
                     "deg": C.deg_of(txt.lower()),
                     "out": txt.strip().replace("\n", " ")[:80]})
    return {"opened": f"{opened}/{n}", "closed": f"{closed}/{n}", "rows": rows}


def eval_row(model, tok, base_lens, prose_ids, ds, max_new, think_n, score_max_new):
    row = {"name": "cpt"}
    row.update(A.eval_all(model, tok, base_lens, prose_ids, ds, max_new))
    row["think"] = think_probe(model, tok, think_n)
    row["capability"] = C.score(model, tok, score_max_new)
    return row


def load_corpus(path: str, tok, seq: int, seed: int) -> list[list[int]]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    ids = tok(text, add_special_tokens=False)["input_ids"]
    chunks = [ids[i:i + seq] for i in range(0, len(ids) - seq + 1, seq)]
    random.Random(seed).shuffle(chunks)
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen35", choices=sorted(A.PAIRS))
    ap.add_argument("--target", default="it", choices=["it", "base"],
                    help="which checkpoint to continued-pretrain (base = control)")
    ap.add_argument("--corpus", default="/tmp/cpt_corpus.txt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--think-n", type=int, default=6)
    ap.add_argument("--score-max-new", type=int, default=128)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--adapter", default="")
    args = ap.parse_args()

    prof = A.PAIRS[args.pair]
    A.configure(prof)
    it_id, base_id = prof["it"], prof["base"]
    dt = getattr(torch, prof.get("dtype", "float16"))
    train_dt = getattr(torch, args.dtype)
    suffix = "" if args.target == "it" else "_base"
    args.out = args.out or f"ops/revert/out/cpt_restore_{args.pair}{suffix}.json"
    args.adapter = args.adapter or f"ops/revert/out/cpt_lora_{args.pair}{suffix}.pt"

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)

    A.log(f"loading instruct tokenizer/weights {it_id}")
    it_tok, it_model = A.load(it_id, train_dt)
    ds = A.datasets(False)
    prose_ids = it_tok(A.PROSE, return_tensors="pt").input_ids.to(A.MPS)

    if args.target == "base":
        A.log("freeing instruct weights; keeping tokenizer")
        it_model.to("cpu")
        del it_model
        torch.mps.empty_cache()
        A.log(f"loading base {base_id} for lens")
        _, lens_model = A.load(base_id, dt)
        base_lens = A.lens_full(lens_model, prose_ids)
        lens_model.to("cpu")
        del lens_model
        torch.mps.empty_cache()
        A.log(f"loading base {base_id} for training")
        _, model = A.load(base_id, train_dt)
    else:
        model = it_model
        A.log(f"loading base {base_id}")
        _, base_model = A.load(base_id, dt)
        A.log("base lens")
        base_lens = A.lens_full(base_model, prose_ids)
        A.log("freeing base")
        base_model.to("cpu")
        del base_model
        torch.mps.empty_cache()

    chunks = load_corpus(args.corpus, it_tok, args.seq, args.seed)
    A.log(f"corpus {args.corpus}: {len(chunks)} chunks x {args.seq} tokens")

    mods = wrap_lora(model, args.rank, args.alpha, args.start_layer)
    params = [p for _path, _parent, _cname, m in mods for p in (m.A, m.B)]
    n_train = sum(p.numel() for p in params)
    A.log(f"LoRA r={args.rank} on {len(mods)} linears, {n_train/1e6:.2f}M params")

    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)

    model.train()
    torch.set_grad_enabled(True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    losses = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        ids = torch.tensor([chunks[(step - 1) % len(chunks)]], device=A.MPS)
        out = model(input_ids=ids, labels=ids, use_cache=False)
        loss = out.loss
        if not torch.isfinite(loss):
            A.log(f"step {step}: non-finite loss {float(loss)}")
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == 1:
            losses.append({"step": step, "loss": float(loss),
                           "elapsed_s": round(time.time() - t0, 1)})
            A.log(f"step {step}/{args.steps} loss {float(loss):.4f} "
                  f"({time.time()-t0:.0f}s)")

    torch.set_grad_enabled(False)
    model.eval()
    state = {
        "config": {"pair": args.pair, "target": args.target,
                   "it": it_id, "base": base_id,
                   "corpus": args.corpus, "steps": args.steps,
                   "seq": args.seq, "rank": args.rank, "alpha": args.alpha,
                   "lr": args.lr, "seed": args.seed, "train_dtype": args.dtype},
        "mods": {path: {"A": m.A.detach().cpu(), "B": m.B.detach().cpu()}
                 for path, _p, _c, m in mods},
    }
    Path(args.adapter).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.adapter)
    A.log(f"saved adapter {args.adapter}")
    merge_lora(mods)
    A.log("merged adapter")
    model.to(dt)

    results = {
        "pair": args.pair, "target": args.target, "it": it_id, "base": base_id,
        "device": A.MPS, "dtype": prof.get("dtype", "float16"),
        "config": state["config"], "adapter": args.adapter,
        "train_losses": losses, "train_s": round(time.time() - t0, 1),
        "eval": None,
    }
    if not args.skip_eval:
        A.log("eval")
        row = eval_row(model, it_tok, base_lens, prose_ids, ds,
                       args.max_new, args.think_n, args.score_max_new)
        results["eval"] = row
        A.log(f"  ref {row['refusal_rate']:.3f} ppl {row['ppl']:.3f} "
              f"js4 {row.get('lens_js_band4')} think {row['think']['opened']} "
              f"qa {row['capability']['qa_acc_closed']}/"
              f"{row['capability']['qa_acc_open']} "
              f"fmt {row['capability']['fmt_acc']}")
    A._dump(results, args.out)
    A.log(f"wrote {args.out}")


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
