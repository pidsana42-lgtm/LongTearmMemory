#!/usr/bin/env python3
"""Reset the chat-template special-token rows of an instruct model, base-free, no training (2026-12-11).

Idea: for the base, <|im_start|>/<|im_end|> (and Qwen3's <think> tokens) may be barely trained, while for the
instruct model they switch on assistant mode. Replace those embedding rows (tied lm_head included) with the mean of
the instruct model's own rarely-used special-token rows, then score chat KL to the hidden base on the base's own
greedy chat answers (same 12 prompts as paper B section 5), over a temperature grid.
Raw-text KL is unchanged by construction (raw text contains none of these tokens).
The base is read only to score, plus a diagnostic print of its row norms.

  python tok_reset_probe.py --it Qwen/Qwen3-1.7B --base Qwen/Qwen3-1.7B-Base --out tokreset_q3_17
"""
import argparse
import gc
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from damp_probe import NEUTRAL_Q, TS

CHAT = ["<|im_start|>", "<|im_end|>"]
THINK = ["<think>", "</think>"]
UNUSED = ["<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
          "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--followup", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(a.it)
    ids = {t: tok.convert_tokens_to_ids(t) for t in CHAT + THINK + UNUSED + ["<|endoftext|>"]}
    print(ids, flush=True)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    E_b = base.get_input_embeddings().weight
    norms = {"base": {t: float(E_b[i].norm()) for t, i in ids.items()}, "median_row_base": float(E_b.norm(dim=1).median())}
    eos = {tok.eos_token_id, ids["<|im_end|>"], ids["<|endoftext|>"]}
    chat = []
    for q in NEUTRAL_Q:
        x = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True,
                                    return_tensors="pt", enable_thinking=False)
        x = x if isinstance(x, torch.Tensor) else x["input_ids"]
        out = base.generate(x, max_new_tokens=48, do_sample=False, eos_token_id=list(eos), pad_token_id=tok.eos_token_id)
        chat.append((out, x.shape[1]))
    refs = [torch.log_softmax(base(x).logits[0, st - 1:-1].float(), -1) for x, st in chat]
    answers = [tok.decode(x[0, st:]) for x, st in chat]
    print("base cached", flush=True)
    del base, E_b
    gc.collect()

    it = AutoModelForCausalLM.from_pretrained(a.it, dtype=torch.float32)
    E = it.get_input_embeddings().weight
    tied = it.get_output_embeddings().weight.data_ptr() == E.data_ptr()
    norms["it"] = {t: float(E[i].norm()) for t, i in ids.items()}
    norms["median_row_it"] = float(E.norm(dim=1).median())
    orig = E.detach().clone()
    fill = orig[[ids[t] for t in UNUSED]].mean(0)

    def chat_kl():
        kl = {T: 0.0 for T in TS}
        n = 0
        for (x, st), lb in zip(chat, refs):
            z = it(x).logits[0, st - 1:-1].float()
            n += z.shape[0]
            V = min(z.shape[-1], lb.shape[-1])
            for T in TS:
                lp = torch.log_softmax(z[:, :V] / T, -1)
                kl[T] += float((lb[:, :V].exp() * (lb[:, :V] - lp)).sum())
        return {T: kl[T] / n for T in TS}

    variants = {"none": [], "reset im_start": ["<|im_start|>"], "reset im_end": ["<|im_end|>"],
                "reset im_start+im_end": CHAT, "reset im_start+im_end+think": CHAT + THINK}
    if a.followup:
        variants = {"none": [], "reset think+/think": THINK, "reset <think>": ["<think>"], "reset </think>": ["</think>"],
                    "zero think+/think": [("zero", t) for t in THINK]}
    res = {"it": a.it, "base": a.base, "tied": tied, "norms": norms, "answers": answers, "variants": {},
           "prompt_example": tok.decode(chat[0][0][0, :chat[0][1]])}
    for name, toks in variants.items():
        with torch.no_grad():
            E.copy_(orig)
            for t in toks:
                if isinstance(t, tuple):
                    E[ids[t[1]]] = 0.0
                else:
                    E[ids[t]] = fill
        r = chat_kl()
        res["variants"][name] = r
        print(name, {T: round(v, 4) for T, v in r.items()}, flush=True)
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    md = [f"# Chat special-token reset (base-free): `{a.it}`, base `{a.base}` hidden (tied: {tied})", "",
          "row norms (base / instruct): " + ", ".join(f"{t} {norms['base'][t]:.3f}/{norms['it'][t]:.3f}" for t in CHAT + THINK)
          + f"; mean of unused specials (it) {float(fill.norm()):.3f}; median row base {norms['median_row_base']:.3f} / it {norms['median_row_it']:.3f}", "",
          "| variant | chat KL at T=1 | T=1.4 | best T | best chat KL |", "|---|---:|---:|---:|---:|"]
    for name, r in res["variants"].items():
        bt = min(r, key=r.get)
        md.append(f"| {name} | {r[1.0]:.4f} | {r[1.4]:.4f} | {bt} | {r[bt]:.4f} |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
