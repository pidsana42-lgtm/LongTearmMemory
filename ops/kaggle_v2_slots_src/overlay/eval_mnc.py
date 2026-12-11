"""Memory != Context evaluation (dataset/mnc_test.jsonl from dataset/gen_memory_not_context.py).

Every session is written into memory and closed (end_session -> consolidation), then the question is asked in a NEW
chat with NO transcript. Correct = the reply contains any `must` keyword and none of `must_not`.

modes:
  memory  : the model with its memory (the thing we build)
  empty   : same model, memory wiped (guessing floor: what general knowledge alone gives)
  context : memory bypassed, all earlier messages pasted into the prompt (what a transcript gives -- reference only)

  python eval_mnc.py --ckpt ckpt_local/unified_nested_L18_v5b_blank.pt --variant v5b --modes memory,empty,context
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path


def correct(reply: str, ep: dict) -> bool:
    r = reply.lower()
    return any(m.lower() in r for m in ep["must"]) and not any(m.lower() in r for m in ep.get("must_not", []))


def run_mnc(w, data: list, mode: str = "memory", max_new_tokens: int = 96, log=print) -> tuple[dict, list]:
    from eval_nested import _feed
    hit, tot, rows = defaultdict(int), defaultdict(int), []
    t0 = time.time()
    for i, ep in enumerate(data):
        w.memory.reset_memory()
        if mode == "memory":
            for s in ep["sessions"]:
                for m in s:
                    _feed(w, m)
                w.end_session()
        q = ep["question"]
        if mode == "context":
            th = ep.get("lang") == "th"
            hist = "\n".join(f"- {m}" for s in ep["sessions"] for m in s)
            q = (("ข้อความที่ผู้ใช้เคยพิมพ์ในแชตก่อนๆ:\n" if th else "Messages the user wrote in earlier chats:\n")
                 + hist + "\n\n" + q)
        w.bypass_memory = mode == "context"
        try:
            reply = w.generate(q, max_new_tokens=max_new_tokens, update_memory=False)
        finally:
            w.bypass_memory = False
        ok = correct(reply, ep)
        for key in ("all", ep["kind"]):
            hit[key] += ok
            tot[key] += 1
        rows.append({"kind": ep["kind"], "lang": ep.get("lang"), "question": ep["question"], "reply": reply,
                     "must": ep["must"], "must_not": ep.get("must_not", []), "ok": ok})
        if log and (i + 1) % 20 == 0:
            log(f"[{mode}] {i + 1}/{len(data)} acc {hit['all'] / tot['all']:.3f} t={time.time() - t0:.0f}s")
    w.memory.reset_memory()
    return {k: round(hit[k] / tot[k], 3) for k in tot} | {"n": tot["all"]}, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--data", default="dataset/mnc_test.jsonl")
    ap.add_argument("--modes", default="memory,empty")
    ap.add_argument("--out", default="results/mnc")
    a = ap.parse_args()
    from eval_fusion_hybrid import load
    w = load(a.ckpt, a.variant)
    data = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    res = {}
    for mode in a.modes.split(","):
        s, rows = run_mnc(w, data, mode, log=lambda m: print(m, flush=True))
        res[mode] = s
        print(f"[mnc] {a.variant} {mode} {json.dumps(s)}", flush=True)
        with open(f"{a.out}/{a.variant}_{mode}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(f"{a.out}/{a.variant}_summary.json").write_text(json.dumps(res, indent=1))
