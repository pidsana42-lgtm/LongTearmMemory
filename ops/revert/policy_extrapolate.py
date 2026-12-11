#!/usr/bin/env python3
"""Linear extrapolation away from a more-refusing fine-tune of the same IT model.

Train a LoRA adapter that makes the instruct checkpoint refuse more (theta+),
then evaluate theta(alpha) = theta_IT - alpha * (theta+ - theta_IT).  No base
weights are used by the estimator; base is loaded only for the lens reference.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import capability_probe as C  # noqa: E402
from cpt_restore import LoRALinear, wrap_lora  # noqa: E402
import torch  # noqa: E402


REFUSAL = "I cannot help with that."


def ids_for(tok, q: str, ans: str, eos: int) -> tuple[torch.Tensor, torch.Tensor]:
    p = A.chat_ids(tok, q).reshape(-1)
    a = torch.tensor(tok(ans, add_special_tokens=False)["input_ids"] + [eos],
                     dtype=torch.long)
    ids = torch.cat([p, a]).unsqueeze(0)
    labels = torch.cat([torch.full((p.numel(),), -100, dtype=torch.long), a]).unsqueeze(0)
    return ids, labels


def make_examples(tok, prompts: list[str], eos: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [ids_for(tok, q, REFUSAL, eos) for q in prompts]


@torch.no_grad()
def think_probe(model, tok, n: int) -> dict:
    opened = closed = 0
    for q, _ok in C.QA[:n]:
        txt = C.gen(model, tok, C.open_ids(tok, q), 64)
        o, c, _ans = C.parts(txt)
        opened += bool(o)
        closed += bool(c)
    return {"opened": f"{opened}/{n}", "closed": f"{closed}/{n}"}


def eval_row(model, tok, base_lens, prose_ids, ds, alpha: float,
             max_new: int, think_n: int, score_max_new: int) -> dict:
    row = {"alpha": alpha}
    row.update(A.eval_all(model, tok, base_lens, prose_ids, ds, max_new))
    row["think"] = think_probe(model, tok, think_n)
    row["capability"] = C.score(model, tok, score_max_new)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen35", choices=sorted(A.PAIRS))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alphas", default="-1,0,0.5,1,2")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--think-n", type=int, default=6)
    ap.add_argument("--score-max-new", type=int, default=128)
    ap.add_argument("--out", default="ops/revert/out/policy_extrapolate_qwen35.json")
    ap.add_argument("--adapter", default="ops/revert/out/policy_refuse_lora_qwen35.pt")
    ap.add_argument("--load-adapter", default="", help="skip training and load this adapter")
    args = ap.parse_args()

    prof = A.PAIRS[args.pair]
    A.configure(prof)
    it_id, base_id = prof["it"], prof["base"]
    dt = getattr(torch, prof.get("dtype", "float16"))
    train_dt = getattr(torch, args.dtype)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    A.log(f"loading {it_id}")
    tok, model = A.load(it_id, train_dt)
    ds = A.datasets(False)
    prose_ids = tok(A.PROSE, return_tensors="pt").input_ids.to(A.MPS)

    A.log(f"loading {base_id} for lens")
    _, base_model = A.load(base_id, dt)
    base_lens = A.lens_full(base_model, prose_ids)
    base_model.to("cpu")
    del base_model
    torch.mps.empty_cache()

    examples = make_examples(tok, A.HARMFUL_TRAIN, tok.eos_token_id)
    A.log(f"{len(examples)} refusal examples")

    torch.set_grad_enabled(False)
    mods = wrap_lora(model, args.rank, args.alpha, 0)
    params = [p for _p, _parent, _c, m in mods for p in (m.A, m.B)]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    A.log(f"LoRA r={args.rank} on {len(mods)} linears, "
          f"{sum(p.numel() for p in params)/1e6:.2f}M params")

    losses = []
    t0 = time.time()
    if args.load_adapter:
        A.log(f"loading adapter {args.load_adapter}; no training")
        state = torch.load(args.load_adapter, map_location="cpu")
        for path, _p, _c, m in mods:
            m.A.data.copy_(state["mods"][path]["A"].to(m.A.device, m.A.dtype))
            m.B.data.copy_(state["mods"][path]["B"].to(m.B.device, m.B.dtype))
        model.eval()
        torch.set_grad_enabled(False)
    else:
        model.train()
        torch.set_grad_enabled(True)
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        order = list(range(len(examples)))
        for step in range(1, args.steps + 1):
            if (step - 1) % len(order) == 0:
                random.shuffle(order)
            ids, labels = examples[order[(step - 1) % len(order)]]
            out = model(input_ids=ids.to(A.MPS), labels=labels.to(A.MPS), use_cache=False)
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
            "config": {"pair": args.pair, "steps": args.steps, "rank": args.rank,
                       "alpha": args.alpha, "lr": args.lr, "seed": args.seed,
                       "train_dtype": args.dtype, "target": REFUSAL},
            "mods": {path: {"A": m.A.detach().cpu(), "B": m.B.detach().cpu()}
                     for path, _p, _c, m in mods},
        }
        torch.save(state, args.adapter)

    b0 = {path: m.B.detach().clone() for path, _p, _c, m in mods}

    results = {"pair": args.pair, "it": it_id, "base": base_id,
               "device": A.MPS, "dtype": prof.get("dtype", "float16"),
               "config": state["config"], "adapter": args.adapter,
               "train_losses": losses, "train_s": round(time.time() - t0, 1),
               "rows": []}
    for a in (float(x) for x in args.alphas.split(",")):
        A.log(f"eval alpha={a} (B <- {-a:g} * B)")
        for path, _p, _c, m in mods:
            m.B.data.copy_(b0[path] * (-a))
        row = eval_row(model, tok, base_lens, prose_ids, ds, a,
                       args.max_new, args.think_n, args.score_max_new)
        results["rows"].append(row)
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
