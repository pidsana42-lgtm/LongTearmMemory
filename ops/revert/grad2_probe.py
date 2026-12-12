#!/usr/bin/env python3
"""Gradient-direction probe, round 2 (2026-12-13). No update is applied; the base is read only to score.

Earlier (grad_q3 / adam_q25): on clean raw prose, cos(-grad, base - post) ~ 0.001 in every layer. Two open objections:
  (a) the data were the wrong kind: use text the instruct model has *forgotten* (PPL_it >> PPL_base), chosen from
      messy web (C4) and raw code; a random draw from the same pool is the control.
  (b) the objective was the wrong kind: post-training descended an assistant loss, so *ascending* a public
      assistant SFT loss (SmolTalk, no Qwen data) might point back. Family-free, base-free direction.

For each set S we report, per parameter group (embed/head, early layers, late layers, all):
  pretraining-like sets (wiki, forget, random):  cos(-g_S, base - post)   (does one descent step go toward base?)
  assistant set (smoltalk):                       cos(+g_S, base - post)   (does one ascent step go toward base?)
plus the same with sign(g) (Adam-like). Chance level ~ 1/sqrt(#params).

  python grad2_probe.py --it Qwen/Qwen3-1.7B --base Qwen/Qwen3-1.7B-Base --out grad2_q3_17
"""
import argparse
import json
import math

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--pool", type=int, default=320)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.it)
    it = AutoModelForCausalLM.from_pretrained(a.it, dtype=torch.float32).to(DEV)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).to(DEV)
    base.eval()
    nl = it.config.num_hidden_layers

    def enc(t, n=256):
        return tok(t, return_tensors="pt", add_special_tokens=False).input_ids[:, :n].to(DEV)

    # candidate pool: messy web + raw code
    pool = []
    for name, cfg, split, key in (("allenai/c4", "en", "validation", "text"),
                                  ("codeparrot/codeparrot-clean-valid", None, "train", "content")):
        ds = load_dataset(name, cfg, split=split, streaming=True) if cfg else load_dataset(name, split=split, streaming=True)
        got = 0
        for r in ds:
            if len(r[key]) > 800:
                pool.append(r[key])
                got += 1
            if got >= a.pool // 2:
                break
    gap = []
    with torch.no_grad():
        for t in pool:
            x = enc(t)
            li = float(it(x, labels=x).loss)
            lb = float(base(x, labels=x).loss)
            gap.append(li - lb)
    order = sorted(range(len(pool)), key=lambda i: -gap[i])
    forget = [pool[i] for i in order[:a.n]]
    g = torch.Generator().manual_seed(0)
    rnd = [pool[i] for i in torch.randperm(len(pool), generator=g)[:a.n].tolist()]
    wiki = json.load(open("wikitext2_sel_test.json"))["validation"][:a.n]
    st = []
    for r in load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True):
        m = r["messages"]
        if len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant":
            st.append(m[:2])
        if len(st) >= a.n:
            break
    info = {"pool": len(pool), "forget_gap_mean": sum(gap[i] for i in order[:a.n]) / a.n,
            "random_gap_mean": sum(gap[i] for i in torch.randperm(len(pool), generator=torch.Generator().manual_seed(0))[:a.n].tolist()) / a.n,
            "pool_gap_mean": sum(gap) / len(gap)}
    print("data:", info, flush=True)

    # delta = base - post, kept per parameter on GPU in bf16 to save memory
    base.to("cpu")
    torch.cuda.empty_cache()
    bsd = {n: q.detach() for n, q in base.named_parameters()}
    names = [n for n, _ in it.named_parameters()]

    def grp(n):
        if "embed" in n or "lm_head" in n:
            return "embed/head"
        if ".layers." in n:
            li = int(n.split(".layers.")[1].split(".")[0])
            return "late layers" if li >= nl // 2 else "early layers"
        return "norm/other"

    def grads(kind, texts):
        it.zero_grad(set_to_none=True)
        for t in texts:
            if kind == "chat":
                p = tok.apply_chat_template(t[:1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                full = tok.apply_chat_template(t, tokenize=False, enable_thinking=False)
                x = enc(full, 512)
                lab = x.clone()
                lab[:, :min(len(tok(p, add_special_tokens=False).input_ids), x.shape[1] - 1)] = -100
                loss = it(x, labels=lab).loss
            else:
                x = enc(t)
                loss = it(x, labels=x).loss
            (loss / len(texts)).backward()
        sgn = -1.0 if kind != "chat" else 1.0  # descent for pretraining-like sets, ascent for the assistant set
        acc = {}
        with torch.no_grad():
            for n, p in it.named_parameters():
                d = bsd[n].to(DEV, non_blocking=True).float().sub_(p).reshape(-1)
                v = p.grad.reshape(-1).mul_(sgn)
                st4 = (float(v @ d), float(v @ v), float(d @ d), float(torch.sign(v) @ d), v.numel())
                del d
                p.grad = None
                for k in (grp(n), "ALL"):
                    s = acc.setdefault(k, [0.0, 0.0, 0.0, 0.0, 0.0])
                    for j in range(5):
                        s[j] += st4[j]
        torch.cuda.empty_cache()
        return {k: {"cos": s[0] / math.sqrt(s[1] * s[2] + 1e-30), "cos_sign": s[3] / math.sqrt(s[4] * s[2] + 1e-30),
                    "chance": 1 / math.sqrt(s[4])} for k, s in acc.items()}

    res = {"it": a.it, "base": a.base, "data": info, "sets": {}}
    for label, kind, texts in (("wiki (clean prose), descent", "pt", wiki), ("forget (PPL_it >> PPL_base), descent", "pt", forget),
                               ("random from same pool, descent", "pt", rnd), ("smoltalk assistant loss, ASCENT", "chat", st)):
        res["sets"][label] = grads(kind, texts)
        print(label, json.dumps({k: round(v["cos"], 5) for k, v in res["sets"][label].items()}), flush=True)
        json.dump(res, open(a.out + ".json", "w"), indent=1)
    groups = ["ALL", "embed/head", "early layers", "late layers", "norm/other"]
    md = [f"# Gradient direction round 2: `{a.it}` (base `{a.base}` read only to score)", "",
          f"forget set: mean NLL gap (it - base) {info['forget_gap_mean']:.3f} nats/token vs random {info['random_gap_mean']:.3f}; "
          f"chance cos {res['sets'][next(iter(res['sets']))]['ALL']['chance']:.1e}", "",
          "| set | " + " | ".join(f"cos {g}" for g in groups) + " | cos(sign) ALL | cos(sign) late |",
          "|---|" + "---:|" * (len(groups) + 2)]
    for label, r in res["sets"].items():
        md.append(f"| {label} | " + " | ".join(f"{r[g]['cos']:+.4f}" if g in r else "" for g in groups)
                  + f" | {r['ALL']['cos_sign']:+.4f} | {r['late layers']['cos_sign']:+.4f} |")
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
