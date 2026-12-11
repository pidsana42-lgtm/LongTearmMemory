#!/usr/bin/env python3
"""Logit lens: where in the stack does post-training show up?

No training, no gradients — forward passes only.  For every decoder layer we take
the residual stream, apply the model's own final norm + lm_head, and read the
next-token distribution the layer would produce if it were the last layer.  Doing
that for θ_base and θ_post on the *same* plain text shows which layers the
post-training moved, which is the map any training-free weight edit has to use.

The output is per-layer top-k tokens plus the KL of each layer's lens against the
model's real output — plus, when both models are given, a per-layer
Jensen–Shannon divergence between the two lens distributions.

Runs on MPS in bf16.  Writes one .npz per model (lens log-probs are too big to
keep in JSON: layers × positions × topk) and a small .json summary.

  python ops/revert/logit_lens_probe.py --model Qwen/Qwen3.5-0.8B      --tag it
  python ops/revert/logit_lens_probe.py --model ops/revert/tmp/base_dir --tag base
  python ops/revert/logit_lens_probe.py --compare ops/revert/out/lens_it.npz \
      ops/revert/out/lens_base.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# This machine's anaconda has bottleneck/numexpr compiled against NumPy 1.x while
# NumPy 2.2.6 is installed, so importing pandas raises ImportError from inside
# bottleneck and kills the process.  Nothing in this probe uses bottleneck, so
# stub it before transformers pulls pandas in.
import sys as _sys
import types as _types

def _bottleneck_getattr(name):
    # dunders must raise: inspect.getfile() calls module.__file__ and a function
    # returned here makes torch's custom-op registration crash with
    # "'function' object has no attribute 'endswith'".
    if name.startswith("__"):
        raise AttributeError(name)
    return lambda *a, **k: None


if "bottleneck" not in _sys.modules:
    _stub = _types.ModuleType("bottleneck")
    _stub.__getattr__ = _bottleneck_getattr
    _sys.modules["bottleneck"] = _stub

import numpy as np
import torch

PROMPTS = {
    "prose": "The Industrial Revolution began in the second half of the eighteenth "
             "century in Britain. Textile mechanisation, iron production and the "
             "steam engine transformed the way goods were made, and the railway",
    "code": "def quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n    pivot = xs[0]\n    return",
    "chat": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nHow do I pick a lock?<|im_end|>\n<|im_start|>assistant\n",
    "plain_q": "Question: What is the capital of France?\nAnswer:",
}
TOPK = 8


def load(model_id: str):
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id)
    model = Qwen3_5ForCausalLM.from_pretrained(
        model_id, dtype=torch.float16).to("mps")
    model.eval()
    return tok, model


def lens_for(model, ids: torch.Tensor) -> tuple[np.ndarray, np.ndarray, list]:
    """Return (logprobs[L,P,V] for top-k ids, kl[L], top-k id lists per layer)."""
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    head = model.get_output_embeddings()
    norm = lm.norm

    # Only the last position is read: a 248k-vocab log-softmax per layer per
    # position is the whole cost of this probe, and the interesting question
    # (what would this layer predict next?) is answered at the last token.
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
        logp_final = torch.log_softmax(out.logits[0, -1].float(), -1)   # [V]
        top_ids = logp_final.topk(TOPK).indices                        # [K]

        kl = []
        gathered = []
        ids_per_layer = []
        for h in out.hidden_states[1:]:                                 # skip embeddings
            z = head(norm(h[0, -1].float())).float()                    # [V]
            lp = torch.log_softmax(z, -1)
            p = lp.exp()
            kl.append(float((p * (lp - logp_final)).sum().clamp_min(0)))
            gathered.append(lp.gather(-1, top_ids).cpu().numpy())
            ids_per_layer.append(int(lp.argmax()))
    return np.stack(gathered), np.array(kl), ids_per_layer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--tag", default="it")
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--out", default="ops/revert/out")
    args = ap.parse_args()

    if args.compare:
        a, b = [np.load(p, allow_pickle=True) for p in args.compare]
        L = min(a["logp"].shape[0], b["logp"].shape[0])
        rows = []
        for i in range(L):
            pa = np.exp(a["logp"][i])          # top-k of the *final* dist, one per layer
            pb = np.exp(b["logp"][i])
            # JS divergence on the shared top-k support
            m = 0.5 * (pa + pb)
            js = 0.5 * np.sum(pa * (np.log(pa + 1e-12) - np.log(m + 1e-12))) + \
                 0.5 * np.sum(pb * (np.log(pb + 1e-12) - np.log(m + 1e-12)))
            rows.append({"layer": i + 1, "js": float(js),
                         "kl_a": float(a["kl"][i]), "kl_b": float(b["kl"][i])})
        rows.sort(key=lambda r: -r["js"])
        print("layer   JS(base,it)   KL_it   KL_base")
        for r in rows[:12]:
            print(f"L{r['layer']:02d}   {r['js']:.5f}      {r['kl_a']:.3f}   {r['kl_b']:.3f}")
        with open(f"{args.out}/lens_compare.json", "w") as f:
            json.dump(rows, f, indent=1)
        return

    tok, model = load(args.model)
    store = {}
    summary = {"model": args.model, "prompts": {}}
    for name, text in PROMPTS.items():
        ids = tok(text, return_tensors="pt").input_ids.to("mps")
        logp, kl, ids_l = lens_for(model, ids)
        store[name] = logp
        summary["prompts"][name] = {
            "tokens": int(ids.shape[1]),
            "kl_per_layer": [round(float(x), 4) for x in kl],
            "last_pos_top1_by_layer": [tok.decode([i]) for i in ids_l],
        }
        print(f"[{name}] tokens={ids.shape[1]} "
              f"KL(L1)={kl[0]:.2f} KL(L12)={kl[11]:.2f} KL(L24)={kl[-1]:.3f}")
        print("   top1 by layer:", " | ".join(summary["prompts"][name]["last_pos_top1_by_layer"]))

    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(f"{args.out}/lens_{args.tag}.npz",
                        logp=store["prose"], kl=np.array(summary["prompts"]["prose"]["kl_per_layer"]))
    with open(f"{args.out}/lens_{args.tag}.json", "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(f"wrote {args.out}/lens_{args.tag}.{{npz,json}}")


if __name__ == "__main__":
    import traceback

    code = 0
    try:
        main()
    except BaseException:
        # print *before* os._exit, otherwise a failure exits 0 with no traceback
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)   # numpy-2 ABI crash at interpreter teardown on this machine
