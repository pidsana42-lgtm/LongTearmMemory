#!/usr/bin/env python3
"""Where does the remaining chat KL live, and do three more base-free, training-free variants beat rule A? (2026-12-12)

Same protocol as rules_probe.py (48 prompts, base greedy answers in the chat context, base read only to score,
T* from the instruct model's own wikitext-2 val PPL). All knobs below are FIXED IN ADVANCE (none can be tuned
base-free on chat contexts):

  diagnostics   per answer position and per target-token category, KL for IT+template vs rule A
  mechanism     control rows <- mean of unused specials, split into input side only / output (logit) side only / both
  A variants    "<q>" (no newline), "<q>\n\n"
  gated contrast  l = l_plain + a * 1[p_plain >= 0.1 max] * 1[KL(p_plain||p_chat) >= 0.5] * (l_plain - l_chat), a = 0.25
  steering      v = mean over the 48 prompts of h_l(chat prompt, last token) - h_l(plain prompt, last token),
                l = L // 2; while scoring the plain (rule A) context, remove the v-component at layer l (lambda = 1)

  python diag_probe.py --it Qwen/Qwen3-0.6B --base Qwen/Qwen3-0.6B-Base --out diag_q3_06
"""
import argparse
import gc
import json
import math
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from family_free2 import NEUTRAL, TS
from rules_probe import CTRL, EXTRA, UNUSED, as_ids

FUNC = set("the a an of to and or in on at for with by from as is are was were be been it its this that these those "
           "which who what when where how why not no but if than then so can will would should could may might do does "
           "did has have had i you he she we they them his her their our your my me us there here".split())
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BUCKETS = [(0, 5), (5, 10), (10, 20), (20, 48)]


def category(s, is_eos):
    if is_eos:
        return "eos"
    t = s.strip()
    if t == "":
        return "whitespace/newline"
    if re.fullmatch(r"[\W_]+", t):
        return "punct/markdown"
    if t.lower() in FUNC:
        return "function word"
    return "content"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dt = getattr(torch, a.dtype)
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(a.it)
    ids = {t: tok.convert_tokens_to_ids(t) for t in CTRL + UNUSED}
    eos = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0:
            eos.add(i)

    def chat_prefix(q):
        return as_ids(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True,
                                              add_generation_prompt=True, return_tensors="pt", enable_thinking=False)).to(DEV)

    def enc(s):
        return tok(s, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)

    qs = list(NEUTRAL) + list(EXTRA)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=dt).to(DEV)
    items = []
    for q in qs:
        pc = chat_prefix(q)
        out = base.generate(pc, max_new_tokens=48, do_sample=False, eos_token_id=list(eos), pad_token_id=tok.eos_token_id)
        c = out[:, pc.shape[1]:]
        lb = torch.log_softmax(base(out).logits[0, pc.shape[1] - 1:-1].float(), -1).half()
        cats = [category(tok.decode([int(t)]), int(t) in eos) for t in c[0]]
        items.append({"q": q, "c": c, "lb": lb, "cats": cats})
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
    tied = it.get_output_embeddings().weight.data_ptr() == E.data_ptr()
    rows = [ids[t] for t in CTRL]
    fill = E[[ids[t] for t in UNUSED]].float().mean(0)
    L = it.config.num_hidden_layers
    lay = L // 2

    # T* (unchanged model, family_free2 protocol)
    texts = json.load(open("wikitext2_sel_test.json"))["validation"][:24]
    nll = {T: 0.0 for T in TS}
    n = 0
    for t in texts:
        x = enc(t)[:, :128]
        z = it(x).logits[0, 7:-1].float()
        tgt = x[0, 8:]
        n += tgt.shape[0]
        for T in TS:
            nll[T] -= float(torch.log_softmax(z / T, -1).gather(1, tgt[:, None]).sum())
    Tstar = min(TS, key=lambda T: nll[T])
    print("T*", Tstar, flush=True)

    # hooks: steering at layer `lay`, and capture of the final normed hidden (input of lm_head)
    state = {"steer": None, "h": None}

    def steer_hook(mod, inp, out):
        if state["steer"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        v = state["steer"].float()  # fp32: h @ v overflows in fp16 (NaN on Kaggle T4, 4B)
        hf = h.float()
        h = (hf - (hf @ v)[..., None] * v / (v @ v)).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    it.model.layers[lay].register_forward_hook(steer_hook)
    it.lm_head.register_forward_hook(lambda m, i, o: state.__setitem__("h", i[0]))

    # chat steering vector from the prompts alone (no answers, no base)
    hid = {}
    for ctx in ("chat", "plain"):
        acc = 0
        for q in qs:
            x = chat_prefix(q) if ctx == "chat" else enc(f"{q}\n")
            acc = acc + it(x, output_hidden_states=True).hidden_states[lay + 1][0, -1].float()
        hid[ctx] = acc / len(qs)
    vchat = hid["chat"] - hid["plain"]
    print("steer layer", lay, "|v|", float(vchat.norm()), flush=True)

    def run(q, c, ctx, mode=None):
        p = {"chat": chat_prefix(q), "plain": enc(f"{q}\n"), "plain_nonl": enc(q), "plain_2nl": enc(f"{q}\n\n")}[ctx]
        x = torch.cat([p, c], 1)
        st = p.shape[1]
        if mode in ("in", "both"):
            emb = it.get_input_embeddings()(x).clone()
            mask = torch.isin(x[0], torch.tensor(rows, device=x.device))
            emb[0, mask] = fill.to(emb.dtype)
            z = it(inputs_embeds=emb).logits[0, st - 1:-1].float()
        else:
            z = it(x).logits[0, st - 1:-1].float()
        if mode in ("out", "both"):
            h = state["h"][0, st - 1:-1].float()
            z[:, rows] = (h @ fill)[:, None].expand(-1, len(rows))
        return torch.log_softmax(z, -1)

    variants = ["IT, chat template", "rule A: q + newline", "A variant: q (no newline)", "A variant: q + 2 newlines",
                "unused-mean rows: input side only", "unused-mean rows: output side only", "unused-mean rows: both",
                "gated contrast a=0.25 (on rule A)", "chat steering removed at L/2 (on rule A)"]
    res = {"it": a.it, "base": a.base, "tied": tied, "T_star": Tstar, "steer_layer": lay, "rows": {}}
    for name in variants:
        tot = {T: 0.0 for T in TS}
        cnt = 0
        pos = [[0.0, 0] for _ in BUCKETS]
        cat = {}
        for item in items:
            q, c = item["q"], item["c"]
            if name.startswith("IT"):
                lp = run(q, c, "chat")
            elif name.startswith("rule A"):
                lp = run(q, c, "plain")
            elif "no newline" in name:
                lp = run(q, c, "plain_nonl")
            elif "2 newlines" in name:
                lp = run(q, c, "plain_2nl")
            elif "input side" in name:
                lp = run(q, c, "chat", "in")
            elif "output side" in name:
                lp = run(q, c, "chat", "out")
            elif name.startswith("unused-mean rows: both"):
                lp = run(q, c, "chat", "both")
            elif name.startswith("gated"):
                lpp, lpc = run(q, c, "plain"), run(q, c, "chat")
                kl_pc = (lpp.exp() * (lpp - lpc)).sum(-1, keepdim=True)
                gate = (lpp >= lpp.max(-1, keepdim=True).values + math.log(0.1)) & (kl_pc >= 0.5)
                lp = lpp + 0.25 * gate * (lpp - lpc)
            else:
                state["steer"] = vchat
                lp = run(q, c, "plain")
                state["steer"] = None
            lb = item["lb"].float()
            V = min(lp.shape[-1], lb.shape[-1])
            for T in TS:
                lt = torch.log_softmax(lp[:, :V] / T, -1)
                k = (lb[:, :V].exp() * (lb[:, :V] - lt)).sum(-1)
                tot[T] += float(k.sum())
                if T == Tstar:
                    for j, kj in enumerate(k.tolist()):
                        for b, (lo, hi) in enumerate(BUCKETS):
                            if lo <= j < hi:
                                pos[b][0] += kj
                                pos[b][1] += 1
                        s = cat.setdefault(item["cats"][j], [0.0, 0])
                        s[0] += kj
                        s[1] += 1
            cnt += lp.shape[0]
        row = {"kl": {T: tot[T] / cnt for T in TS},
               "by_position": {f"{lo}-{hi - 1}": (v[0] / v[1] if v[1] else None, v[1]) for (lo, hi), v in zip(BUCKETS, pos)},
               "by_category": {k: (v[0] / v[1], v[1], v[0] / tot[Tstar]) for k, v in cat.items()}}
        res["rows"][name] = row
        print(f"{name}: T* KL {row['kl'][Tstar]:.4f} | pos {[round(v[0], 3) if v[0] else None for v in row['by_position'].values()]}",
              flush=True)
        json.dump(res, open(a.out + ".json", "w"), indent=1)

    md = [f"# Chat-KL diagnostics and extra base-free variants: `{a.it}` (base `{a.base}` hidden, scoring only)", "",
          f"48 prompts; T* = {Tstar} (instruct val PPL); steering layer {lay} of {L}; tied {tied}", "",
          "| variant | KL T=1 | KL T* | pos 0-4 | 5-9 | 10-19 | 20-47 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in res["rows"].items():
        p = [v[0] for v in r["by_position"].values()]
        md.append(f"| {name} | {r['kl'][1.0]:.4f} | {r['kl'][Tstar]:.4f} | " + " | ".join(f"{x:.3f}" if x is not None else "-" for x in p) + " |")
    md += ["", "KL at T* by target-token category (mean per token / tokens / share of total):", "",
           "| variant | " + " | ".join(["content", "function word", "punct/markdown", "whitespace/newline", "eos"]) + " |",
           "|---|" + "---:|" * 5]
    for name in ("IT, chat template", "rule A: q + newline"):
        r = res["rows"][name]["by_category"]
        md.append(f"| {name} | " + " | ".join(
            f"{r[k][0]:.3f} / {r[k][1]} / {100 * r[k][2]:.0f}%" if k in r else "-"
            for k in ["content", "function word", "punct/markdown", "whitespace/newline", "eos"]) + " |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
