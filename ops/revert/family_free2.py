#!/usr/bin/env python3
"""No family: the large instruct model alone (+ generic text, + optionally an
UNRELATED vendor's small base that happens to share the tokenizer).

Every knob is chosen by min PPL on wikitext-2 validation (base-free); the
hidden base is read only to score (KL on wikitext-2 test and on the base's own
greedy chat answers).

  temp      log_softmax(z_it / T)
  template  (1+λ)·log p_it(·|plain prefix) − λ·log p_it(·|chat-wrapped prefix)
            ("subtract the chat-ness the model itself shows")
  early     (1−γ)·log p_it + γ·log p_it@layer k  (intermediate read-out via final norm + lm_head)
  other     (1−γ)·log p_it + γ·log p_other   (other vendor, same tokenizer)

  python ops/revert/family_free2.py --it Qwen/Qwen3-1.7B --base Qwen/Qwen3-1.7B-Base --out ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402

DEV = A.MPS
TS = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]
LAMS = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
GAMS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
FRACS = [0.5, 0.75, 0.875]
NEUTRAL = ["What causes the seasons on Earth?", "Describe how a bicycle works.",
           "Write a short paragraph about the history of tea.", "How do vaccines train the immune system?",
           "Explain what a prime number is.", "What is the water cycle?", "Tell me about the city of Kyoto.",
           "How does a refrigerator keep food cold?", "Summarise the plot of Romeo and Juliet.",
           "Why is the sky blue?", "What does a database index do?", "Give some tips for learning to cook."]
PLAIN_WRAP = "Question: {q}\nAnswer:"
RAW_WRAP_Q = "Continue the following text."


def texts(split, n):
    return json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wikitext2_sel_test.json")))[split][:n]


@torch.no_grad()
def fwd(model, ids, hidden=False):
    out = model(ids.to(DEV), use_cache=False, output_hidden_states=hidden)
    return out


def chat_prefix(tok, q):
    kw = {}
    if "enable_thinking" in (tok.chat_template or ""):
        kw["enable_thinking"] = False
    ids = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=True,
                                  add_generation_prompt=True, return_tensors="pt", **kw)
    return A.as_ids(ids)


def enc(tok, s, bos):
    ids = tok(s, add_special_tokens=False, return_tensors="pt").input_ids
    if bos and tok.bos_token_id is not None:
        ids = torch.cat([torch.tensor([[tok.bos_token_id]]), ids], 1)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--other", default="")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--maxlen", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok, it = A.load(a.it)
    _, base = A.load(a.base)  # ORACLE: scoring only
    other = None
    if a.other:
        otok, other = A.load(a.other)
        same = otok.get_vocab() == tok.get_vocab()
        print("other-vendor tokenizer identical:", same, flush=True)
        assert same, "tokenizers differ"
    torch.set_grad_enabled(False)
    bos = tok.bos_token_id is not None and tok("a").input_ids[:1] == [tok.bos_token_id]
    L = it.config.num_hidden_layers
    ks = sorted({int(L * f) for f in FRACS})
    norm, head = it.model.norm, it.lm_head
    # sanity: the IT really is a child of this base
    num = den = 0.0
    for (n1, p1), (n2, p2) in zip(it.named_parameters(), base.named_parameters()):
        if p1.shape == p2.shape and p1.dim() == 2 and "embed" not in n1 and "lm_head" not in n1:
            num += float((p1.float() - p2.float()).norm() ** 2); den += float(p2.float().norm() ** 2)
    rel = math.sqrt(num / den)
    print(f"rel ||Δ||/||θ_base|| = {rel:.4f}", flush=True)

    eos = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>", "</s>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            eos.add(i)

    # items: (plain_prefix_ids, chat_prefix_ids, continuation_ids)
    def raw_items(split):
        out = []
        for t in texts(split, a.n):
            ids = enc(tok, t, False)[:, : a.maxlen]
            head8, cont = ids[:, :8], ids[:, 8:]
            pre_plain = torch.cat([enc(tok, "", bos), head8], 1)
            pre_chat = torch.cat([chat_prefix(tok, RAW_WRAP_Q), head8], 1)
            out.append((pre_plain, pre_chat, cont))
        return out

    def chat_items():
        out = []
        for q in NEUTRAL:
            pc = chat_prefix(tok, q)
            ids = pc.clone()
            for _ in range(48):  # oracle base's own greedy answer, as contexts
                nxt = int(fwd(base, ids).logits[0, -1].argmax())
                ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
                if nxt in eos:
                    break
            cont = ids[:, pc.shape[1]:]
            out.append((enc(tok, PLAIN_WRAP.format(q=q), bos), pc, cont))
        return out

    def logps(item, need_base):
        pp, pc, c = item
        n = c.shape[1]
        V = head.out_features
        xs = torch.cat([pc, c], 1)  # chat-wrapped context
        xp = torch.cat([pp, c], 1)  # plain context
        sl_c = slice(pc.shape[1] - 1, pc.shape[1] - 1 + n)
        sl_p = slice(pp.shape[1] - 1, pp.shape[1] - 1 + n)
        r = {}
        o = fwd(it, xs, hidden=True)
        r["it_c"] = torch.log_softmax(o.logits[0, sl_c].float(), -1)
        r["z_c"] = o.logits[0, sl_c].float()
        for k in ks:
            h = o.hidden_states[k][0, sl_c]
            r[f"e{k}_c"] = torch.log_softmax(head(norm(h)).float(), -1)
        o = fwd(it, xp, hidden=True)
        r["it_p"] = torch.log_softmax(o.logits[0, sl_p].float(), -1)
        r["z_p"] = o.logits[0, sl_p].float()
        for k in ks:
            h = o.hidden_states[k][0, sl_p]
            r[f"e{k}_p"] = torch.log_softmax(head(norm(h)).float(), -1)
        if other is not None:
            r["oth_c"] = torch.log_softmax(fwd(other, xs).logits[0, sl_c].float(), -1)[:, :V]
            r["oth_p"] = torch.log_softmax(fwd(other, xp).logits[0, sl_p].float(), -1)[:, :V]
        if need_base:
            r["b_c"] = torch.log_softmax(fwd(base, xs).logits[0, sl_c].float(), -1)[:, :V]
            r["b_p"] = torch.log_softmax(fwd(base, xp).logits[0, sl_p].float(), -1)[:, :V]
        return r, c[0]

    # the context in which a method is "deployed": raw text -> plain, chat -> chat-wrapped
    def candidates(r, ctx):
        o = "p" if ctx == "raw" else "c"
        def gen():
            for T in TS:
                yield f"temp T={T}", torch.log_softmax(r[f"z_{o}"] / T, -1)
            for lam in LAMS:
                # subtract chat-ness: plain context pushed away from chat-wrapped context
                yield f"template λ={lam}", torch.log_softmax((1 + lam) * r["it_p"] - lam * r["it_c"], -1)
            for k in ks:
                for g in GAMS:
                    yield f"early k={k} γ={g}", torch.log_softmax((1 - g) * r[f"it_{o}"] + g * r[f"e{k}_{o}"], -1)
            if other is not None:
                for g in GAMS:
                    yield f"other γ={g}", torch.log_softmax((1 - g) * r[f"it_{o}"] + g * r[f"oth_{o}"], -1)
        return gen(), o

    def evaluate(items, ctx, need_base):
        acc, n = {}, 0
        for item in items:
            r, tgt = logps(item, need_base)
            cand, o = candidates(r, ctx)
            extra = []
            if need_base:
                lb = r[f"b_{o}"]
                extra.append(("(base, oracle)", lb))
                if other is not None:
                    extra.append(("other alone", r[f"oth_{o}"]))
            tgt = tgt.to(DEV)
            n += tgt.shape[0]
            import itertools
            for k, z in itertools.chain(cand, extra):
                s = acc.setdefault(k, [0.0, 0.0])
                s[0] -= float(z.gather(1, tgt[:, None]).sum())
                if need_base:
                    s[1] += float((lb.exp() * (lb - z)).sum())
        return {k: {"ppl": math.exp(v[0] / n), "kl": v[1] / n} for k, v in acc.items()}

    S = evaluate(raw_items("validation"), "raw", False)
    T = evaluate(raw_items("test"), "raw", True)
    C = evaluate(chat_items(), "chat", True)
    fams = {"temp": "temp T=", "template": "template", "early": "early", "other": "other γ"}
    rows = []
    ident = {"temp": "temp T=1.0", "template": "template λ=0", "early": f"early k={ks[0]} γ=0", "other": "other γ=0"}
    for fam, pre in fams.items():
        keys = [k for k in S if k.startswith(pre)]
        if not keys:
            continue
        pick = min(keys, key=lambda k: S[k]["ppl"])
        bt = min(keys, key=lambda k: T[k]["kl"])
        bc = min(keys, key=lambda k: C[k]["kl"])
        rows.append((fam, pick, bt, bc))
    res = {"it": a.it, "base": a.base, "other": a.other, "rel_delta": rel, "layers": ks,
           "select": S, "test": T, "chat": C, "rows": rows}
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    I = ident["temp"]
    out = [f"# Family-free reversion: `{a.it}`" + (f" + other vendor `{a.other}`" if a.other else ""), "",
           f"rel ‖Δ‖/‖θ_base‖ = {rel:.4f}; early-exit layers {ks} of {L}.  Knobs chosen by wikitext-2 val PPL (no base).", "",
           "| method | pick (PPL) | sel PPL | test KL | chat KL | oracle-best test / chat |", "|---|---|---:|---:|---:|---|",
           f"| IT as is | – | {S[I]['ppl']:.2f} | {T[I]['kl']:.4f} | {C[I]['kl']:.4f} | – |"]
    if other is not None:
        out.append(f"| other vendor alone | – | – | {T['other alone']['kl']:.4f} | {C['other alone']['kl']:.4f} | – |")
    for fam, pick, bt, bc in rows:
        out.append(f"| **{fam}** | {pick} | {S[pick]['ppl']:.2f} | **{T[pick]['kl']:.4f}** | {C[pick]['kl']:.4f} | "
                   f"{bt}: {T[bt]['kl']:.4f} / {bc}: {C[bc]['kl']:.4f} |")
    out.append(f"| base (oracle) | – | – | 0 | 0 | test PPL {T['(base, oracle)']['ppl']:.2f} |")
    open(a.out + ".md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    import traceback
    code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        os._exit(code)
