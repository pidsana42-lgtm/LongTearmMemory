#!/usr/bin/env python3
"""Pre-registered replication of two fixed base-free, training-free rules for chat-context distribution (2026-12-12).

Rules (fixed BEFORE this run; chosen on Qwen3-1.7B in REPORT_TH 6.50, so 1.7B is NOT held out; 0.6B and 4B are):
  A (prompt level) : feed only "<question>\n" (no chat template, no <think>), then log_softmax(z / T*)
  B (weight level) : chat template, but the rows of <|im_start|>, <|im_end|>, <think>, </think> set to zero
                     (input embedding and, if untied, lm_head), then log_softmax(z / T*)
T* = argmin over TS of the instruct model's own wikitext-2 VALIDATION perplexity, exactly as family_free2.py
(24 texts x 128 tokens, 8-token head as prefix). Raw text contains no control tokens, so T* is the same for every
variant and neither rule changes raw-text behaviour.

Secondary (also fixed before the run, reported separately): self-contrast within the instruct model,
  log p_hat = log p(.|plain) - a [log p(.|chat) - log p(.|plain)], a in {0.5, 1.0}, applied only to tokens with
  p(.|plain) >= 0.1 max (plausibility gate; other tokens keep log p(.|plain)), then / T*. a cannot be chosen
  base-free (raw text has no chat context; paper B's lambda went to 0), so it is fixed in advance.

Setup matches family_free2.py (paper B Figure 7b): its 12 NEUTRAL prompts, chat prefix with enable_thinking=False,
base greedy answer up to 48 tokens, KL(base || est) on those answer tokens with the base in the chat context.
A further 36 prompts (EXTRA, written before this run) test replication. The base is read only to score.

  python rules_probe.py --it Qwen/Qwen3-0.6B --base Qwen/Qwen3-0.6B-Base --out rules_q3_06
"""
import argparse
import gc
import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from family_free2 import NEUTRAL, PLAIN_WRAP, TS

EXTRA = ["How do bees make honey?", "What is the difference between weather and climate?",
         "Explain how a compass works.", "Describe the life cycle of a butterfly.",
         "What is inflation in economics?", "How do airplanes stay in the air?",
         "Tell me about the Great Wall of China.", "What is the role of the heart in the body?",
         "Explain how rainbows form.", "What is a black hole?", "Describe how bread is made.",
         "What are the main causes of erosion?", "How does a solar panel produce electricity?",
         "Write a short paragraph about the ocean.", "What is the purpose of a library?",
         "Explain what gravity is.", "How do plants absorb water?", "Tell me about the planet Mars.",
         "What is a volcano?", "Describe how a train works.", "What is the function of the lungs?",
         "Why do leaves change colour in autumn?", "Explain how a battery stores energy.",
         "What is the history of the bicycle?", "How does the internet send information?",
         "What is photosynthesis used for?", "Describe a typical day on a farm.",
         "What is an earthquake?", "How do birds migrate?", "Explain what a fraction is.",
         "What are clouds made of?", "Tell me about the Amazon rainforest.", "How does a microwave oven heat food?",
         "What is the moon made of?", "Explain how soap cleans things.", "Why do we have time zones?"]
CTRL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
UNUSED = ["<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
          "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>"]

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def as_ids(x):
    return x if isinstance(x, torch.Tensor) else x["input_ids"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--maxlen", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(a.it)
    ids = {t: tok.convert_tokens_to_ids(t) for t in CTRL + UNUSED}
    eos = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>", "</s>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            eos.add(i)

    def chat_prefix(q):
        return as_ids(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True,
                                              add_generation_prompt=True, return_tensors="pt", enable_thinking=False)).to(DEV)

    def enc(s):
        return tok(s, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)

    prompts = [("neutral12", q) for q in NEUTRAL] + [("extra36", q) for q in EXTRA]

    # ---- base: greedy answers + reference log-probs in the chat context (scoring only) ----
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=dt).to(DEV)
    items = []
    for grp, q in prompts:
        pc = chat_prefix(q)
        out = base.generate(pc, max_new_tokens=48, do_sample=False, eos_token_id=list(eos), pad_token_id=tok.eos_token_id)
        c = out[:, pc.shape[1]:]
        lb = torch.log_softmax(base(out).logits[0, pc.shape[1] - 1:-1].float(), -1).half()
        items.append({"grp": grp, "q": q, "c": c, "lb": lb})
    print("base cached", len(items), flush=True)
    del base
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass

    it = AutoModelForCausalLM.from_pretrained(a.it, dtype=dt).to(DEV)
    E = it.get_input_embeddings().weight
    H = it.get_output_embeddings().weight
    tied = H.data_ptr() == E.data_ptr()
    rows = [ids[t] for t in CTRL]
    origE, origH = E[rows].clone(), H[rows].clone()
    fill_unused = E[[ids[t] for t in UNUSED]].mean(0)
    norms = {t: float(E[ids[t]].float().norm()) for t in CTRL}
    norms["median_row"] = float(E.float().norm(dim=1).median())

    # ---- T* from the instruct model's own validation PPL (family_free2 protocol) ----
    texts = json.load(open("wikitext2_sel_test.json"))["validation"][:a.n]
    nll = {T: 0.0 for T in TS}
    n = 0
    for t in texts:
        x = enc(t)[:, :a.maxlen]
        z = it(x).logits[0, 7:-1].float()
        tgt = x[0, 8:]
        n += tgt.shape[0]
        for T in TS:
            nll[T] -= float(torch.log_softmax(z / T, -1).gather(1, tgt[:, None]).sum())
    ppl = {T: math.exp(nll[T] / n) for T in TS}
    Tstar = min(TS, key=ppl.get)
    print("val PPL", {T: round(v, 2) for T, v in ppl.items()}, "T*", Tstar, flush=True)

    def set_rows(mode):
        E[rows] = origE
        if not tied:
            H[rows] = origH
        if mode == "zero":
            E[rows] = 0
            if not tied:
                H[rows] = 0
        elif mode == "unused":
            E[rows] = fill_unused

    def prefix(q, ctx):
        return {"chat": chat_prefix(q), "plain": enc(f"{q}\n"), "qa": enc(PLAIN_WRAP.format(q=q))}[ctx]

    variants = [("IT, chat template", "chat", None), ("rule A: no template (q + newline)", "plain", None),
                ("rule B: zero control rows", "chat", "zero"), ("ref: Question/Answer prompt (paper B)", "qa", None),
                ("ref: control rows <- mean unused specials", "chat", "unused"),
                ("secondary: self-contrast a=0.5, gated", "contrast", 0.5),
                ("secondary: self-contrast a=1.0, gated", "contrast", 1.0)]
    res = {"it": a.it, "base": a.base, "dtype": a.dtype, "tied": tied, "norms": norms, "val_ppl": ppl, "T_star": Tstar,
           "variants": {}}
    def logits(q, c, ctx):
        p = prefix(q, ctx)
        return it(torch.cat([p, c], 1)).logits[0, p.shape[1] - 1:-1].float()

    for name, ctx, rowmode in variants:
        set_rows(None if ctx == "contrast" else rowmode)
        acc = {}
        for item in items:
            if ctx == "contrast":
                # log p_hat = lp_plain - a (lp_chat - lp_plain), contrast only where p_plain >= 0.1 max p_plain
                lpp = torch.log_softmax(logits(item["q"], item["c"], "plain"), -1)
                lpc = torch.log_softmax(logits(item["q"], item["c"], "chat"), -1)
                gate = lpp >= lpp.max(-1, keepdim=True).values + math.log(0.1)
                z = torch.where(gate, lpp - rowmode * (lpc - lpp), lpp)
            else:
                z = logits(item["q"], item["c"], ctx)
            lb = item["lb"].float()
            V = min(z.shape[-1], lb.shape[-1])
            for T in TS:
                kl = float((lb[:, :V].exp() * (lb[:, :V] - torch.log_softmax(z[:, :V] / T, -1))).sum())
                for g in (item["grp"], "all48"):
                    s = acc.setdefault(g, {}).setdefault(T, [0.0, 0])
                    s[0] += kl
                    s[1] += z.shape[0]
        res["variants"][name] = {g: {T: v[0] / v[1] for T, v in d.items()} for g, d in acc.items()}
        r = res["variants"][name]
        print(name, {g: (round(r[g][1.0], 4), round(r[g][Tstar], 4)) for g in r}, flush=True)
        json.dump(res, open(a.out + ".json", "w"), indent=1)

    md = [f"# Pre-registered rules A/B (base-free, no training): `{a.it}`, base `{a.base}` hidden",
          "", f"dtype {a.dtype}; tied {tied}; T* = {Tstar} from the instruct model's wikitext-2 val PPL "
          f"({ppl[Tstar]:.2f} vs {ppl[1.0]:.2f} at T=1). Chat KL(base || est) on base greedy answers.", "",
          "| variant | neutral12 T=1 | neutral12 T* | extra36 T=1 | extra36 T* | all48 T* | all48 oracle-best T |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in res["variants"].items():
        bt = min(r["all48"], key=r["all48"].get)
        md.append(f"| {name} | {r['neutral12'][1.0]:.4f} | {r['neutral12'][Tstar]:.4f} | {r['extra36'][1.0]:.4f} | "
                  f"{r['extra36'][Tstar]:.4f} | {r['all48'][Tstar]:.4f} | {r['all48'][bt]:.4f} (T={bt}) |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
