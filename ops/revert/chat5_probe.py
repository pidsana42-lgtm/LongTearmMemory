#!/usr/bin/env python3
"""chat5 (2026-12-13): combinations of the three chat4 gains, fixed before the run: power law (T, g by val PPL)
inside the 8-wrapper median, with and without late attention x0.7. Built on chat4:

chat4 (2026-12-13): non-linear logit warps, 8-wrapper median, late attention damping. Built on chat3:
  power law z' = sign(z - mean)|z - mean|^g / T, (T, g) by val PPL; entropy temperature T_t = 1 + a H_t^b, (a, b) by
  val PPL; median over 8 fixed pretraining-style wrappers of log softmax(z / T*); attention output x0.7 in the last 4
  layers (one value, fixed in advance; val PPL reported). All on the rule-A prompt unless the wrapper replaces it.

chat3: chat2 plus a sampled-at-T=1 base target and four more base-free openings.

Added (fixed before the run): few-shot document anchoring (two fixed encyclopedia sentences before the question);
long raw-text KV flooding (~1024 tokens of WikiText-2 *test* text before the question; validation is used for T*);
top-1 penalty (subtract 1 nat from the top logit at answer positions 0-4, then T*).
Target 2: the base samples its answer at T=1 (unbiased sequence-level estimate of KL(base || est)).

Redesigned chat-context evaluation (2026-12-13), replacing the chat-template protocol of family_free2 / rules_probe.

Problem found in REPORT_TH 6.53: under the chat template, Qwen3 bases answer mostly with degenerate repetition
("umably\\n" x N, "czasownik\\n" x N), so chat KL measured how well an estimate predicts garbage.

New protocol (fixed before the run):
  * the hidden base answers each of the 48 prompts greedily (48 tokens) under a prompt it understands:
        "Question: <q>\\nAnswer:"
  * degenerate answers are dropped by a fixed rule: fewer than 40% distinct tokens, or any line repeated 3+ times
  * KL(p_base(. | QA prompt) || p_est(. | est prompt)) per token along the kept answers
The base is read only to build and score this reference. Estimates (all base-free; knobs fixed or chosen by
WikiText-2 validation perplexity as in paper B section 5):
  IT + chat template (T = 1 and T*); IT + QA prompt (T*); rule A "<q>\\n" (T*);
  doc wrapper 'In this section we consider the question "<q>"\\n\\n' (T*); rule A with T decaying 2.0 -> T* (tau 5);
  family mixture (1 - g) log p_it(QA) + g log p_small(QA), g by val PPL; small base alone (QA).

  python chat2_probe.py --it Qwen/Qwen3-1.7B --base Qwen/Qwen3-1.7B-Base --small Qwen/Qwen3-0.6B-Base --out chat2_q3_17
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
GAMS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
QA = "Question: {q}\nAnswer:"


def degenerate(ids, text):
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    rep = any(lines.count(ln) >= 3 for ln in set(lines))
    return len(set(ids)) < 0.4 * max(len(ids), 1) or rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--small", default="")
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

    def enc(s):
        return tok(s, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)

    def chat_prefix(q):
        return as_ids(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True,
                                              add_generation_prompt=True, return_tensors="pt",
                                              enable_thinking=False)).to(DEV)

    qs = list(NEUTRAL) + list(EXTRA)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=dt).to(DEV)
    items, dropped = [], []
    torch.manual_seed(0)
    for q, samp in [(q, s) for s in (False, True) for q in qs]:
        p = enc(QA.format(q=q))
        out = base.generate(p, max_new_tokens=48, do_sample=samp, temperature=1.0 if samp else None, top_p=1.0 if samp else None,
                            top_k=0 if samp else None, eos_token_id=list(eos), pad_token_id=tok.eos_token_id)
        c = out[:, p.shape[1]:]
        text = tok.decode(c[0])
        if degenerate(c[0].tolist(), text):
            dropped.append(text[:60])
            continue
        lb = torch.log_softmax(base(out).logits[0, p.shape[1] - 1:-1].float(), -1).half()
        items.append({"q": q, "c": c, "lb": lb, "text": text, "grp": "sampled_T1" if samp else "greedy"})
    print(f"base cached: kept {len(items)} / {2 * len(qs)}, dropped {len(dropped)}", flush=True)
    del base
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()

    it = AutoModelForCausalLM.from_pretrained(a.it, dtype=dt).to(DEV)
    small = AutoModelForCausalLM.from_pretrained(a.small, dtype=dt).to(DEV) if a.small else None

    def pw(z, T, gm):
        zc = z - z.mean(-1, keepdim=True)
        return torch.sign(zc) * zc.abs().pow(gm) / T

    def ent(z, al, be):
        lp = torch.log_softmax(z, -1)
        H = -(lp.exp() * lp).sum(-1, keepdim=True)
        return z / (1 + al * H.clamp_min(0).pow(be))

    L = it.config.num_hidden_layers
    hooks = []

    def damp_on():
        for i in range(L - 4, L):
            hooks.append(it.model.layers[i].self_attn.register_forward_hook(
                lambda m, inp, out: ((out[0] * 0.7,) + tuple(out[1:])) if isinstance(out, tuple) else out * 0.7))

    def damp_off():
        while hooks:
            hooks.pop().remove()

    # base-free selection on WikiText-2 validation (family_free2 protocol: 24 x 128 tokens, 8-token head)
    texts = json.load(open("wikitext2_sel_test.json"))["validation"][:24]
    nllT = {T: 0.0 for T in TS}
    nllG = {g: 0.0 for g in GAMS}
    n = 0
    for t in texts:
        x = enc(t)[:, :128]
        zi = it(x).logits[0, 7:-1].float()
        tgt = x[0, 8:]
        n += tgt.shape[0]
        for T in TS:
            nllT[T] -= float(torch.log_softmax(zi / T, -1).gather(1, tgt[:, None]).sum())
        if small is not None:
            li = torch.log_softmax(zi, -1)
            ls = torch.log_softmax(small(x).logits[0, 7:-1].float(), -1)
            V = min(li.shape[-1], ls.shape[-1])
            for g in GAMS:
                m = torch.log_softmax((1 - g) * li[:, :V] + g * ls[:, :V], -1)
                nllG[g] -= float(m.gather(1, tgt[:, None]).sum())
    Ts = min(TS, key=nllT.get)
    GS = [0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
    AB = [(al, be) for al in (0.1, 0.2, 0.3, 0.5, 0.8) for be in (0.5, 1.0)]
    nllP = {(T, gm): 0.0 for T in TS for gm in GS}
    nllE = {k: 0.0 for k in AB}
    for t in texts:
        x = enc(t)[:, :128]
        zi = it(x).logits[0, 7:-1].float()
        tgt = x[0, 8:]
        for (T, gm) in nllP:
            nllP[(T, gm)] -= float(torch.log_softmax(pw(zi, T, gm), -1).gather(1, tgt[:, None]).sum())
        for k in AB:
            nllE[k] -= float(torch.log_softmax(ent(zi, *k), -1).gather(1, tgt[:, None]).sum())
    TP, GP = min(nllP, key=nllP.get)
    AE, BE = min(nllE, key=nllE.get)
    damp_on()
    nd = 0.0
    for t in texts:
        x = enc(t)[:, :128]
        zi = it(x).logits[0, 7:-1].float()
        nd -= float(torch.log_softmax(zi / Ts, -1).gather(1, x[0, 8:][:, None]).sum())
    damp_off()
    vppl = {"T*": math.exp(nllT[Ts] / n), "power": math.exp(nllP[(TP, GP)] / n), "entropy": math.exp(nllE[(AE, BE)] / n),
            "attn_damp_T*": math.exp(nd / n), "T=1": math.exp(nllT[1.0] / n) if 1.0 in nllT else None}
    print("power (T, g)", TP, GP, "entropy (a, b)", AE, BE, "val ppl", vppl, flush=True)
    gs = min(GAMS, key=nllG.get) if small is not None else None
    print("T*", Ts, "gamma*", gs, flush=True)

    flood = enc("\n".join(json.load(open("wikitext2_sel_test.json"))["test"]))[:, :1024]
    shots = ("The Nile is a major north-flowing river in northeastern Africa. It is about 6,650 km long and flows "
             "into the Mediterranean Sea.\n\nPhotosynthesis is the process by which green plants use sunlight to make "
             "food from carbon dioxide and water.\n\n")

    def lp_it(q, c, ctx):
        p = {"chat": lambda: chat_prefix(q), "qa": lambda: enc(QA.format(q=q)), "plain": lambda: enc(f"{q}\n"),
             "doc": lambda: enc(f'In this section we consider the question "{q}"\n\n'),
             "shots": lambda: enc(shots + f"{q}\n"),
             "flood": lambda: torch.cat([flood, enc(f"\n\n{q}\n")], 1)}[ctx]()
        return it(torch.cat([p, c], 1)).logits[0, p.shape[1] - 1:-1].float()

    def decay(nt):
        t = torch.arange(nt, device=DEV, dtype=torch.float32)[:, None]
        return Ts + (2.0 - Ts) * torch.exp(-t / 5.0)

    def top1pen(q, c):
        z = lp_it(q, c, "plain").clone()
        k = min(5, z.shape[0])
        idx = z[:k].argmax(-1)
        z[torch.arange(k, device=z.device), idx] -= 1.0 * Ts  # 1 nat after dividing by T*
        return torch.log_softmax(z / Ts, -1)

    WRAP = ["The following is an excerpt from an encyclopedia article.\n\n{q}\n",
            "Chapter 3. Review questions\n\n{q}\n",
            "Posted by user1 on a discussion forum:\n\n{q}\n",
            "Abstract. In this paper we address the question: {q}\n",
            "NEWS - Readers often ask: {q}\n",
            "\"{q}\" she asked, looking out of the window.\n",
            "Dictionary entry. Usage note: {q}\n",
            "Technical manual, section 2.1. {q}\n"]

    def med8(q, c, warp=None):
        lps = []
        for w in WRAP:
            p = enc(w.format(q=q))
            z = it(torch.cat([p, c], 1)).logits[0, p.shape[1] - 1:-1].float()
            lps.append(torch.log_softmax(warp(z) if warp else z / Ts, -1))
        return torch.log_softmax(torch.stack(lps).median(0).values, -1)

    def med8_pw(q, c):
        return med8(q, c, lambda z: pw(z, TP, GP))

    def med8_pw_damp(q, c):
        damp_on()
        try:
            return med8_pw(q, c)
        finally:
            damp_off()

    def pw_damp(q, c):
        damp_on()
        try:
            return torch.log_softmax(pw(lp_it(q, c, "plain"), TP, GP), -1)
        finally:
            damp_off()

    def damped(q, c):
        damp_on()
        try:
            return torch.log_softmax(lp_it(q, c, "plain") / Ts, -1)
        finally:
            damp_off()

    variants = [("rule A (q + newline), T*", lambda q, c: torch.log_softmax(lp_it(q, c, "plain") / Ts, -1)),
                (f"rule A, power law T={TP} g={GP}", lambda q, c: torch.log_softmax(pw(lp_it(q, c, "plain"), TP, GP), -1)),
                ("rule A, power law + late attention x0.7", pw_damp),
                ("median over 8 wrappers, power law", med8_pw),
                ("median over 8 wrappers, power law + late attention x0.7", med8_pw_damp)]
    if small is not None:
        def lp_small(q, c):
            p = enc(QA.format(q=q))
            return torch.log_softmax(small(torch.cat([p, c], 1)).logits[0, p.shape[1] - 1:-1].float(), -1)

        def mix(q, c):
            li = torch.log_softmax(lp_it(q, c, "qa"), -1)
            ls = lp_small(q, c)
            V = min(li.shape[-1], ls.shape[-1])
            return torch.log_softmax((1 - gs) * li[:, :V] + gs * ls[:, :V], -1)
        pass  # small-base rows are in chat4
    if False:
        variants += [(f"family mixture, QA prompt, gamma={gs}", mix), ("small base alone, QA prompt", lp_small)]

    res = {"val_ppl": vppl, "power": [TP, GP], "entropy": [AE, BE], "it": a.it, "base": a.base, "small": a.small, "dtype": a.dtype, "T_star": Ts, "gamma_star": gs,
           "kept": len(items), "dropped": dropped, "answers": [i["text"] for i in items], "rows": {}}
    for name, fn in variants:
        acc = {}
        for item in items:
            lp = fn(item["q"], item["c"])
            lb = item["lb"].float()
            V = min(lp.shape[-1], lb.shape[-1])
            lpv = torch.log_softmax(lp[:, :V], -1)
            k = float((lb[:, :V].exp() * (lb[:, :V] - lpv)).sum())
            for g in (item["grp"], "all"):
                s = acc.setdefault(g, [0.0, 0])
                s[0] += k
                s[1] += lp.shape[0]
        res["rows"][name] = {g: v[0] / v[1] for g, v in acc.items()}
        print(f"{name}: " + ", ".join(f"{g} {v:.4f}" for g, v in res["rows"][name].items()), flush=True)
        json.dump(res, open(a.out + ".json", "w"), indent=1)

    md = [f"# chat5: base answers under a QA prompt (greedy and sampled at T=1), degenerate dropped: `{a.it}`", "",
          f"base `{a.base}` hidden (scoring only); kept {len(items)} / {res.get("n_targets", len(qs))} answers; T* = {Ts}; "
          f"gamma* = {gs}; dtype {a.dtype}", "",
          "| estimate | KL, all kept | greedy target | sampled T=1 target |", "|---|---:|---:|---:|"]
    for name, r in res["rows"].items():
        md.append(f"| {name} | {r['all']:.4f} | {r.get('greedy', float('nan')):.4f} | {r.get('sampled_T1', float('nan')):.4f} |")
    md += ["", "Kept base answers (first 6):", ""] + [f"- {t[:120]!r}" for t in res["answers"][:6]]
    md += ["", "Dropped (degenerate):", ""] + [f"- {t!r}" for t in dropped]
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
