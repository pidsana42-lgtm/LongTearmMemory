#!/usr/bin/env python3
"""Can the answer opening be pulled closer to the base without the base? (2026-12-13)

Same protocol as rules_probe.py / diag_probe.py (48 prompts, base greedy answers in the chat context, base read
only to score, T* from the instruct model's own wikitext-2 val PPL). Every setting is FIXED IN ADVANCE, because
none can be tuned base-free on chat contexts (raw text has no answer opening):

  rule A            "<q>\n", T*                                       (reference)
  doc wrapper 1     'In this section we consider the question "<q>"\n\n', T*
  doc wrapper 2     "The following is an excerpt from an encyclopedia article.\n\n<q>\n\n", T*
  position offset   rule A with position_ids + 1024 (sanity check: RoPE depends only on relative positions,
                    so this should equal rule A up to floating-point error)
  decaying T        rule A with T(t) = T* + (2.0 - T*) exp(-t / 5)   (t = answer position, from 0)
  decaying T to 1   rule A with T(t) = 1 + (2.0 - 1) exp(-t / 5)

  python opening_probe.py --it Qwen/Qwen3-4B --base Qwen/Qwen3-4B-Base --dtype float16 --out opening_q3_4
"""
import argparse
import gc
import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from family_free2 import NEUTRAL, TS
from rules_probe import EXTRA, as_ids

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BUCKETS = [(0, 5), (5, 10), (10, 20), (20, 48)]
WRAP = {"plain": "{q}\n",
        "doc1": 'In this section we consider the question "{q}"\n\n',
        "doc2": "The following is an excerpt from an encyclopedia article.\n\n{q}\n\n"}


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
    eos = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0:
            eos.add(i)

    def chat_prefix(q):
        return as_ids(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True,
                                              add_generation_prompt=True, return_tensors="pt",
                                              enable_thinking=False)).to(DEV)

    def enc(s):
        return tok(s, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)

    qs = list(NEUTRAL) + list(EXTRA)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=dt).to(DEV)
    items = []
    for q in qs:
        pc = chat_prefix(q)
        out = base.generate(pc, max_new_tokens=48, do_sample=False, eos_token_id=list(eos), pad_token_id=tok.eos_token_id)
        items.append({"q": q, "c": out[:, pc.shape[1]:],
                      "lb": torch.log_softmax(base(out).logits[0, pc.shape[1] - 1:-1].float(), -1).half(),
                      "opening": tok.decode(out[0, pc.shape[1]:pc.shape[1] + 8])})
    print("base cached", len(items), flush=True)
    del base
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()

    it = AutoModelForCausalLM.from_pretrained(a.it, dtype=dt).to(DEV)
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
    Ts = min(TS, key=lambda T: nll[T])
    print("T*", Ts, flush=True)

    def logits(q, c, wrap, offset=0):
        p = enc(WRAP[wrap].format(q=q))
        x = torch.cat([p, c], 1)
        kw = {}
        if offset:
            kw["position_ids"] = torch.arange(offset, offset + x.shape[1], device=DEV)[None]
        return it(x, **kw).logits[0, p.shape[1] - 1:-1].float()

    def temps(nt, mode):
        t = torch.arange(nt, device=DEV, dtype=torch.float32)[:, None]
        end = {"const": Ts, "decayT*": Ts, "decay1": 1.0}[mode]
        if mode == "const":
            return torch.full_like(t, Ts)
        return end + (2.0 - end) * torch.exp(-t / 5.0)

    variants = [("rule A (q + newline), T*", "plain", 0, "const"),
                ("doc wrapper 1 (section/question), T*", "doc1", 0, "const"),
                ("doc wrapper 2 (encyclopedia excerpt), T*", "doc2", 0, "const"),
                ("rule A + position offset 1024 (sanity check)", "plain", 1024, "const"),
                ("rule A, T decays 2.0 -> T*", "plain", 0, "decayT*"),
                ("rule A, T decays 2.0 -> 1.0", "plain", 0, "decay1")]
    res = {"it": a.it, "base": a.base, "dtype": a.dtype, "T_star": Ts,
           "openings": [i["opening"] for i in items], "rows": {}}
    for name, wrap, off, tm in variants:
        tot, cnt = 0.0, 0
        pos = [[0.0, 0] for _ in BUCKETS]
        for item in items:
            z = logits(item["q"], item["c"], wrap, off)
            lb = item["lb"].float()
            V = min(z.shape[-1], lb.shape[-1])
            lp = torch.log_softmax(z[:, :V] / temps(z.shape[0], tm), -1)
            k = (lb[:, :V].exp() * (lb[:, :V] - lp)).sum(-1)
            tot += float(k.sum())
            cnt += k.shape[0]
            for j, kj in enumerate(k.tolist()):
                for b, (lo, hi) in enumerate(BUCKETS):
                    if lo <= j < hi:
                        pos[b][0] += kj
                        pos[b][1] += 1
        row = {"kl": tot / cnt, "by_position": {f"{lo}-{hi - 1}": v[0] / v[1] for (lo, hi), v in zip(BUCKETS, pos)}}
        res["rows"][name] = row
        print(f"{name}: KL {row['kl']:.4f} | pos {[round(v, 3) for v in row['by_position'].values()]}", flush=True)
        json.dump(res, open(a.out + ".json", "w"), indent=1)

    md = [f"# Answer-opening variants (base-free, settings fixed in advance): `{a.it}`, base `{a.base}` hidden", "",
          f"48 prompts; T* = {Ts}; dtype {a.dtype}. Chat KL(base || est) along the base's greedy chat answers.", "",
          "| variant | chat KL | pos 0-4 | 5-9 | 10-19 | 20-47 |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in res["rows"].items():
        md.append(f"| {name} | {r['kl']:.4f} | " + " | ".join(f"{v:.3f}" for v in r["by_position"].values()) + " |")
    md += ["", "Base answer openings (first 8 tokens), first 12 prompts:", ""]
    md += [f"- {repr(o)}" for o in res["openings"][:12]]
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
