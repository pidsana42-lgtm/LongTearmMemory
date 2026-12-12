#!/usr/bin/env python3
"""Template stripping and alternative fills for the control-token rows, base-free, no training (2026-12-12).

Follow-up to REPORT_TH 6.47 / 6.49. The hidden base is scored on its own greedy chat answers (12 prompts, chat
template, enable_thinking=False). The instruct model predicts the SAME answer tokens, either
  (a) after the same chat prompt with the 4 control rows (<|im_start|>, <|im_end|>, <think>, </think>) replaced by
      some fill vector (tied lm_head included), or
  (b) after a stripped prompt with no control tokens at all.
Raw text contains none of these tokens, so raw-text behaviour is unchanged by construction in every variant.

  python tmpl_probe.py --it Qwen/Qwen3-1.7B --base Qwen/Qwen3-1.7B-Base --out tmpl_q3_17
"""
import argparse
import gc
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from damp_probe import NEUTRAL_Q, TS
from tok_reset_probe import CHAT, THINK, UNUSED

CTRL = CHAT + THINK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(a.it)
    ids = {t: tok.convert_tokens_to_ids(t) for t in CTRL + UNUSED + ["<|endoftext|>"]}
    punct = {s: tok.encode(s, add_special_tokens=False) for s in ["\n", ":", " "]}
    print("punct ids", punct, flush=True)
    assert all(len(v) == 1 for v in punct.values())

    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    eos = {tok.eos_token_id, ids["<|im_end|>"], ids["<|endoftext|>"]}
    chat = []
    for q in NEUTRAL_Q:
        x = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True,
                                    return_tensors="pt", enable_thinking=False)
        x = x if isinstance(x, torch.Tensor) else x["input_ids"]
        out = base.generate(x, max_new_tokens=48, do_sample=False, eos_token_id=list(eos), pad_token_id=tok.eos_token_id)
        chat.append((out, x.shape[1]))
    refs = [torch.log_softmax(base(x).logits[0, st - 1:-1].float(), -1) for x, st in chat]
    answers = [x[0, st:] for x, st in chat]
    print("base cached", flush=True)
    del base
    gc.collect()

    it = AutoModelForCausalLM.from_pretrained(a.it, dtype=torch.float32)
    E = it.get_input_embeddings().weight
    tied = it.get_output_embeddings().weight.data_ptr() == E.data_ptr()
    rows = [ids[t] for t in CTRL]
    origC = E[rows].detach().clone()
    fills = {"mean of unused specials (6.47 rule)": E[[ids[t] for t in UNUSED]].detach().mean(0),
             "mean of '\\n', ':', ' '": E[[v[0] for v in punct.values()]].detach().mean(0),
             "'\\n' row": E[punct["\n"][0]].detach().clone(),
             "zero": torch.zeros_like(origC[0])}

    def prompt_ids(q, mode):
        if mode == "chat":
            x = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True,
                                        return_tensors="pt", enable_thinking=False)
            return x if isinstance(x, torch.Tensor) else x["input_ids"]
        text = {"plain": f"{q}\n", "qa": f"Question: {q}\nAnswer:"}[mode]
        return tok(text, return_tensors="pt").input_ids

    def chat_kl(mode):
        kl = {T: 0.0 for T in TS}
        n = 0
        for q, ans, lb in zip(NEUTRAL_Q, answers, refs):
            p = prompt_ids(q, mode)
            x = torch.cat([p, ans[None]], 1)
            st = p.shape[1]
            z = it(x).logits[0, st - 1:-1].float()
            n += z.shape[0]
            V = min(z.shape[-1], lb.shape[-1])
            for T in TS:
                lp = torch.log_softmax(z[:, :V] / T, -1)
                kl[T] += float((lb[:, :V].exp() * (lb[:, :V] - lp)).sum())
        return {T: kl[T] / n for T in TS}

    variants = [("IT, chat template (no change)", "chat", None)]
    variants += [(f"chat template, 4 control rows <- {k}", "chat", k) for k in fills]
    variants += [("stripped: question + newline", "plain", None), ("stripped: Question/Answer", "qa", None)]
    res = {"it": a.it, "base": a.base, "tied": tied, "answers": [tok.decode(x) for x in answers], "variants": {}}
    for name, mode, fk in variants:
        E[rows] = origC if fk is None else fills[fk]
        r = chat_kl(mode)
        res["variants"][name] = r
        print(name, {T: round(v, 4) for T, v in r.items()}, flush=True)
        json.dump(res, open(a.out + ".json", "w"), indent=1)
    md = [f"# Template stripping / control-row fills (base-free, no training): `{a.it}`, base `{a.base}` hidden (tied: {tied})", "",
          f"{len(NEUTRAL_Q)} prompts; KL(base || instruct) on the base's own greedy chat answers.", "",
          "| variant | chat KL T=1 | T=1.4 | best T | best chat KL |", "|---|---:|---:|---:|---:|"]
    for name, r in res["variants"].items():
        bt = min(r, key=r.get)
        md.append(f"| {name} | {r[1.0]:.4f} | {r[1.4]:.4f} | {bt} | {r[bt]:.4f} |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
