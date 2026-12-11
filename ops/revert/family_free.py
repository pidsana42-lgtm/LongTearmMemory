#!/usr/bin/env python3
"""No family at all: only the large instruct model + generic text.

    log p̂ = log_softmax(z_it / T)        T chosen by min PPL on wikitext-2 validation

Post-training sharpens the next-token distribution (IT PPL on raw text >> base,
and IT is over-confident); the only family-free knob is calibration.  Scored
against the hidden base (oracle, scoring only) on wikitext-2 test + base chat answers.
"""
from __future__ import annotations
import argparse, json, math, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
from proxy_logits import Mix, greedy  # noqa: E402
from proxy_gamma import wiki  # noqa: E402

TS = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]


@torch.no_grad()
def logits(model, x):
    return model(x.to(A.MPS), use_cache=False).logits[0].float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--maxlen", type=int, default=192)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = A.PAIRS[a.large]
    tok, it = A.load(P["it"])
    btok, b = A.load(P["base"])  # ORACLE: scoring only
    A.configure(dict(P)); torch.set_grad_enabled(False)
    eos = {btok.eos_token_id, tok.eos_token_id, *(tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>"))}
    eos.discard(None)
    sel = [(x, 1) for x in wiki("validation", a.n, btok, a.maxlen)]
    test = [(x, 1) for x in wiki("test", a.n, btok, a.maxlen)]
    chat = []
    for q in A.NEUTRAL_Q[:12]:
        ids = A.chat_ids(btok, q)
        chat.append((greedy(Mix([(1, b)], "b"), ids, 48, eos), ids.shape[1]))

    def run(seqs, kl):
        acc = {T: [0.0, 0.0] for T in TS}; n = 0; bn = 0.0
        for x, st in seqs:
            zi = logits(it, x)
            zb = logits(b, x) if kl else None
            V = zi.shape[-1] if zb is None else min(zi.shape[-1], zb.shape[-1])
            zi = zi[st - 1:-1, :V]; tgt = x[0, st:]; n += tgt.shape[0]
            lb = torch.log_softmax(zb[st - 1:-1, :V], -1) if kl else None
            if kl: bn -= float(lb.gather(1, tgt[:, None]).sum())
            for T in TS:
                z = torch.log_softmax(zi / T, -1)
                acc[T][0] -= float(z.gather(1, tgt[:, None]).sum())
                if kl: acc[T][1] += float((lb.exp() * (lb - z)).sum())
        return {T: {"ppl": math.exp(v[0] / n), "kl": v[1] / n} for T, v in acc.items()}, (math.exp(bn / n) if kl else None)

    S, _ = run(sel, False); Tt, bppl = run(test, True); C, _ = run(chat, True)
    Ts = min(TS, key=lambda T: S[T]["ppl"])
    bt = min(TS, key=lambda T: Tt[T]["kl"]); bc = min(TS, key=lambda T: C[T]["kl"])
    json.dump({"sel": S, "test": Tt, "chat": C, "pick": Ts, "base_test_ppl": bppl}, open(a.out + ".json", "w"), indent=1, default=str)
    L = [f"# Family-free temperature: `{P['it']}` (base hidden)", "",
         "| row | T | test KL | test PPL | chat KL |", "|---|---:|---:|---:|---:|",
         f"| IT (T=1) | 1.0 | {Tt[1.0]['kl']:.4f} | {Tt[1.0]['ppl']:.2f} | {C[1.0]['kl']:.4f} |",
         f"| **IT, T* by wikitext PPL** | {Ts} | {Tt[Ts]['kl']:.4f} | {Tt[Ts]['ppl']:.2f} | {C[Ts]['kl']:.4f} |",
         f"| oracle-best T | test {bt} / chat {bc} | {Tt[bt]['kl']:.4f} | – | {C[bc]['kl']:.4f} |",
         f"| base (oracle) | – | 0 | {bppl:.2f} | 0 |", "",
         "| T | " + " | ".join(map(str, TS)) + " |", "|---|" + "---:|" * len(TS),
         "| sel PPL | " + " | ".join(f"{S[T]['ppl']:.1f}" for T in TS) + " |",
         "| test KL | " + " | ".join(f"{Tt[T]['kl']:.3f}" for T in TS) + " |",
         "| chat KL | " + " | ".join(f"{C[T]['kl']:.3f}" for T in TS) + " |"]
    open(a.out + ".md", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    import traceback
    code = 0
    try: main()
    except BaseException: traceback.print_exc(); code = 1
    finally: sys.stdout.flush(); os._exit(code)
