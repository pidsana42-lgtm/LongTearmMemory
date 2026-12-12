#!/usr/bin/env python3
"""Control-token subspace projection, base-free and training-free (2026-12-12).

Idea (proposed externally): the chat/think control tokens (<|im_start|>, <|im_end|>, <think>, </think>) may be
written into the residual stream by the last layers. Take the instruct model's own embedding rows of these tokens,
U = top-r right singular vectors, and project U out of the output side of o_proj and down_proj in the last k layers:
    W <- (I - U U^T) W.
Because Qwen3 ties embeddings with lm_head, removing these directions may do no more than suppress those tokens'
logits, so a trivial baseline is included: mask the 4 control-token logits. Also the fixed reset rule of
REPORT_TH 6.47 (control rows <- mean of unused special rows).

Scored on the hidden base (read only to score): chat KL on the base's own greedy answers (same 12 prompts as
paper B section 5 and tok_reset_probe.py) and raw-text KL on wikitext-2 test. T is chosen by wikitext-2 val PPL.

  python proj_probe.py --it Qwen/Qwen3-1.7B --base Qwen/Qwen3-1.7B-Base --out proj_q3_17
"""
import argparse
import gc
import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from damp_probe import NEUTRAL_Q, TS
from tok_reset_probe import CHAT, THINK, UNUSED

CTRL = CHAT + THINK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(a.it)
    ids = {t: tok.convert_tokens_to_ids(t) for t in CTRL + UNUSED + ["<|endoftext|>"]}
    texts = json.load(open("wikitext2_sel_test.json"))
    sel = [tok(t, return_tensors="pt").input_ids[:, :a.maxlen] for t in texts["validation"][:a.n]]
    test = [tok(t, return_tensors="pt").input_ids[:, :a.maxlen] for t in texts["test"][:a.n]]

    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    eos = {tok.eos_token_id, ids["<|im_end|>"], ids["<|endoftext|>"]}
    chat = []
    for q in NEUTRAL_Q:
        x = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True, add_generation_prompt=True,
                                    return_tensors="pt", enable_thinking=False)
        x = x if isinstance(x, torch.Tensor) else x["input_ids"]
        out = base.generate(x, max_new_tokens=48, do_sample=False, eos_token_id=list(eos), pad_token_id=tok.eos_token_id)
        chat.append((out, x.shape[1]))
    ref = {"chat": [torch.log_softmax(base(x).logits[0, st - 1:-1].float(), -1).half() for x, st in chat],
           "test": [torch.log_softmax(base(x).logits[0, :-1].float(), -1).half() for x in test]}
    answers = [tok.decode(x[0, st:]) for x, st in chat]
    print("base cached", flush=True)
    del base
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass

    it = AutoModelForCausalLM.from_pretrained(a.it, dtype=torch.float32)
    E = it.get_input_embeddings().weight
    tied = it.get_output_embeddings().weight.data_ptr() == E.data_ptr()
    layers = it.model.layers
    L = len(layers)
    KMAX = 6
    ctrl_rows = [ids[t] for t in CTRL]
    origC = E[ctrl_rows].detach().clone()                 # only the rows that change
    orig = {i: (layers[i].self_attn.o_proj.weight.detach().clone(), layers[i].mlp.down_proj.weight.detach().clone())
            for i in range(L - KMAX, L)}
    C = origC                                              # (4, d)
    _, S, Vh = torch.linalg.svd(C, full_matrices=False)
    print("singular values of control rows:", [round(float(s), 4) for s in S], flush=True)
    fill = E[[ids[t] for t in UNUSED]].detach().mean(0)
    mask_ids = [ids[t] for t in CTRL]
    state = {"mask": False}

    def evaluate(seqs, refs):
        nll = {T: 0.0 for T in TS}
        kl = {T: 0.0 for T in TS}
        n = 0
        for j, (x, st) in enumerate(seqs):
            z = it(x).logits[0, st - 1:-1].float()
            if state["mask"]:
                z[:, mask_ids] = -1e9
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

    def setup(reset=False, mask=False, r=0, k=0):
        E[ctrl_rows] = origC
        if reset:
            for t in CTRL:
                E[ids[t]] = fill
        state["mask"] = mask
        U = Vh[:r].T if r else None                         # (d, r)
        for i in range(L - KMAX, L):
            wo, wd = orig[i]
            if r and i >= L - k:
                P = torch.eye(U.shape[0]) - U @ U.T
                layers[i].self_attn.o_proj.weight.copy_(P @ wo)
                layers[i].mlp.down_proj.weight.copy_(P @ wd)
            else:
                layers[i].self_attn.o_proj.weight.copy_(wo)
                layers[i].mlp.down_proj.weight.copy_(wd)

    configs = [("IT (no change)", {}),
               ("reset 4 control rows (6.47 rule)", {"reset": True}),
               ("mask 4 control logits", {"mask": True}),
               ("project r=4, last 4 layers", {"r": 4, "k": 4}),
               ("project r=4, last 6 layers", {"r": 4, "k": 6}),
               ("project r=1, last 6 layers", {"r": 1, "k": 6}),
               ("project r=4, last 6 + reset rows", {"r": 4, "k": 6, "reset": True}),
               ("mask logits + reset rows", {"mask": True, "reset": True})]
    res = {"it": a.it, "base": a.base, "tied": tied, "svals": [float(s) for s in S], "answers": answers, "rows": {}}
    for name, cfg in configs:
        setup(**cfg)
        rs = evaluate([(x, 1) for x in sel], None)
        rt = evaluate([(x, 1) for x in test], ref["test"])
        rc = evaluate(chat, ref["chat"])
        Tsel = min(TS, key=lambda T: rs[T]["ppl"])
        row = {"T_sel": Tsel, "sel_ppl": rs[Tsel]["ppl"],
               "test_kl": {T: rt[T]["kl"] for T in TS}, "chat_kl": {T: rc[T]["kl"] for T in TS}}
        res["rows"][name] = row
        print(f"{name}: T_sel {Tsel} sel PPL {rs[Tsel]['ppl']:.2f} | test KL T1 {rt[1.0]['kl']:.4f} Tsel {rt[Tsel]['kl']:.4f}"
              f" | chat KL T1 {rc[1.0]['kl']:.4f} T1.4 {rc[1.4]['kl']:.4f} Tsel {rc[Tsel]['kl']:.4f}", flush=True)
        json.dump(res, open(a.out + ".json", "w"), indent=1)

    md = [f"# Control-token subspace projection (base-free, no training): `{a.it}`, base `{a.base}` hidden (tied: {tied})", "",
          f"{a.n} wikitext-2 val (T selection) / test texts x {a.maxlen} tokens; {len(chat)} base greedy chat answers. "
          f"Singular values of the 4 control rows: {', '.join(f'{s:.3f}' for s in res['svals'])}", "",
          "| variant | T (val PPL) | val PPL | test KL (T sel) | chat KL T=1 | chat KL T=1.4 | chat KL (T sel) | best chat KL (oracle T) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in res["rows"].items():
        T = r["T_sel"]
        bt = min(r["chat_kl"], key=r["chat_kl"].get)
        md.append(f"| {name} | {T} | {r['sel_ppl']:.2f} | {r['test_kl'][T]:.4f} | {r['chat_kl'][1.0]:.4f} | "
                  f"{r['chat_kl'][1.4]:.4f} | {r['chat_kl'][T]:.4f} | {r['chat_kl'][bt]:.4f} (T={bt}) |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
