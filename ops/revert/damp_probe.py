#!/usr/bin/env python3
"""Late-layer residual damping, family-free (no base relative, no training), 2026-12-11.

    h_l = h_{l-1} + a_attn * Attn_l(.) ,  h = h + a_mlp * MLP_l(.)   for the last k layers of the INSTRUCT model,
    then log_softmax(z / T).

(k, a_attn, a_mlp, T) are chosen ONLY by perplexity on wikitext-2 validation (as T was in paper B section 5).
The hidden base is read only to score: KL(base || est) on wikitext-2 test and on the base's own greedy chat answers.
Reported next to the T-only baseline in the same setup, and the oracle-best config.

  python damp_probe.py --it Qwen/Qwen3-1.7B --base Qwen/Qwen3-1.7B-Base --out damp_q3_17
"""
import argparse
import gc
import itertools
import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NEUTRAL_Q = ["What is the capital of France?", "Explain photosynthesis in one sentence.", "What is 17 times 24?",
             "Who wrote Pride and Prejudice?", "What is the boiling point of water?", "Name three primary colours.",
             "What is the largest planet in the solar system?", "How many days are in a leap year?",
             "What does HTTP stand for?", "What is the chemical symbol for gold?", "Who painted the Mona Lisa?",
             "What is the square root of 144?"]
TS = [0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=160)
    ap.add_argument("--ks", default="4,8")
    ap.add_argument("--alphas", default="1,0.7,0.4")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.it)
    texts = json.load(open("wikitext2_sel_test.json"))
    sel = [tok(t, return_tensors="pt").input_ids[:, :a.maxlen] for t in texts["validation"][:a.n]]
    test = [tok(t, return_tensors="pt").input_ids[:, :a.maxlen] for t in texts["test"][:a.n]]

    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    eos = {tok.eos_token_id, *(tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>"))}
    eos.discard(None)
    chat = []
    for q in NEUTRAL_Q:
        ids = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True,
                                      return_tensors="pt", enable_thinking=False)
        ids = ids if isinstance(ids, torch.Tensor) else ids["input_ids"]
        out = base.generate(ids, max_new_tokens=48, do_sample=False, eos_token_id=list(eos), pad_token_id=tok.eos_token_id)
        chat.append((out, ids.shape[1]))
    ref = {}
    for name, seqs in (("test", [(x, 1) for x in test]), ("chat", chat)):
        ref[name] = [torch.log_softmax(base(x).logits[0, st - 1:-1].float(), -1).half() for x, st in seqs]
    print("base cached", flush=True)
    del base
    gc.collect()

    it = AutoModelForCausalLM.from_pretrained(a.it, dtype=torch.float32)
    layers = it.model.layers
    L = len(layers)
    scale = {"attn": [1.0] * L, "mlp": [1.0] * L}

    def hook(kind, i):
        def f(mod, inp, out):
            s = scale[kind][i]
            if s == 1.0:
                return out
            return (out[0] * s,) + tuple(out[1:]) if isinstance(out, tuple) else out * s
        return f

    for i, lay in enumerate(layers):
        lay.self_attn.register_forward_hook(hook("attn", i))
        lay.mlp.register_forward_hook(hook("mlp", i))

    def evaluate(seqs, refs):
        nll = {T: 0.0 for T in TS}
        kl = {T: 0.0 for T in TS}
        n = 0
        for j, (x, st) in enumerate(seqs):
            z = it(x).logits[0, st - 1:-1].float()
            tgt = x[0, st:]
            n += tgt.shape[0]
            lb = refs[j].float() if refs is not None else None
            V = z.shape[-1] if lb is None else min(z.shape[-1], lb.shape[-1])
            for T in TS:
                lp = torch.log_softmax(z[:, :V] / T, -1)
                nll[T] -= float(lp.gather(1, tgt[:, None]).sum())
                if lb is not None:
                    kl[T] += float((lb[:, :V].exp() * (lb[:, :V] - lp)).sum())
        return {T: {"ppl": math.exp(nll[T] / n), "kl": kl[T] / n} for T in TS}

    ks = [int(k) for k in a.ks.split(",")]
    al = [float(x) for x in a.alphas.split(",")]
    configs = [(0, 1.0, 1.0)] + [(k, aa, am) for k in ks for aa, am in itertools.product(al, al) if (aa, am) != (1.0, 1.0)]
    rows = []
    for k, aa, am in configs:
        for i in range(L):
            on = i >= L - k
            scale["attn"][i] = aa if on else 1.0
            scale["mlp"][i] = am if on else 1.0
        rs = evaluate([(x, 1) for x in sel], None)
        rt = evaluate([(x, 1) for x in test], ref["test"])
        rc = evaluate(chat, ref["chat"])
        for T in TS:
            rows.append({"k": k, "a_attn": aa, "a_mlp": am, "T": T, "sel_ppl": rs[T]["ppl"], "test_kl": rt[T]["kl"],
                         "test_ppl": rt[T]["ppl"], "chat_kl": rc[T]["kl"]})
        best = min((r for r in rows if (r["k"], r["a_attn"], r["a_mlp"]) == (k, aa, am)), key=lambda r: r["sel_ppl"])
        print(f"k={k} attn={aa} mlp={am}: best T {best['T']} sel PPL {best['sel_ppl']:.2f} test KL {best['test_kl']:.4f} chat KL {best['chat_kl']:.4f}", flush=True)

    def pick(rs, key):
        return min(rs, key=lambda r: r[key])
    it1 = [r for r in rows if r["k"] == 0 and r["T"] == 1.0][0]
    tonly = pick([r for r in rows if r["k"] == 0], "sel_ppl")
    damp = pick(rows, "sel_ppl")
    o_test, o_chat = pick(rows, "test_kl"), pick(rows, "chat_kl")
    o_test_t, o_chat_t = pick([r for r in rows if r["k"] == 0], "test_kl"), pick([r for r in rows if r["k"] == 0], "chat_kl")
    json.dump({"it": a.it, "base": a.base, "rows": rows}, open(a.out + ".json", "w"), indent=1)

    def line(lab, r):
        return (f"| {lab} | {r['k']} | {r['a_attn']} | {r['a_mlp']} | {r['T']} | {r['sel_ppl']:.2f} | {r['test_kl']:.4f} | "
                f"{r['test_ppl']:.2f} | {r['chat_kl']:.4f} |")
    md = [f"# Late-layer residual damping (family-free): `{a.it}`, base `{a.base}` hidden", "",
          f"{a.n} wikitext-2 val (selection) / test texts x {a.maxlen} tokens; {len(chat)} base greedy chat answers; "
          f"{len(configs)} damping configs x {len(TS)} temperatures", "",
          "| row | last k layers | a_attn | a_mlp | T | val PPL (selection) | test KL | test PPL | chat KL |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
          line("IT (T=1)", it1), line("T only, by val PPL", tonly), line("**damping + T, by val PPL**", damp),
          line("oracle: T only, best test KL", o_test_t), line("oracle: T only, best chat KL", o_chat_t),
          line("oracle: damping + T, best test KL", o_test), line("oracle: damping + T, best chat KL", o_chat)]
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
