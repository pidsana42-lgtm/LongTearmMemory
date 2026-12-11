"""Grow the held-out fusion TEST split to ~500 conversations with NON-Inkling generators (train = Inkling).

Same v2 grid/prompt as train (dataset/fusion_v2.py) but its own seeds; generator gemma-4-31b-it with
gemini-3.5-flash-lite fallback on 503; judged by gemini-3.5-flash-lite (keep all scores >= 4); dropped if the first
user turn matches any train conversation.

  python -m dataset.gen_test_v2 --target 350 --workers 4     # -> dataset/fusion_test_v2.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import threading
import time

from dataset.gen_assistant_templates import ROOT, _clients
from dataset.gen_fusion_scenarios import parse_items
from dataset.fusion_v2 import make_prompts, judge_prompt, parse_judge, normalize, usable, signature

GEN, FALLBACK, JUDGE = "gemma-4-31b-it", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"
KEYS = ("realism", "memory_dependence", "correctness", "consistency", "language")


def call(client, model, prompt, tries=5):
    for a in range(tries):
        try:
            return client.models.generate_content(model=model if a < 2 else FALLBACK, contents=prompt).text, \
                (model if a < 2 else FALLBACK)
        except Exception as e:
            print(f"  retry {type(e).__name__} {str(e)[:80]}", flush=True)
            time.sleep(8)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=350)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    d = ROOT / "dataset"
    out = d / "fusion_test_v2.jsonl"
    train_sigs = set()
    for f in [d / "fusion_train_v2.jsonl", *glob.glob(str(d / "fusion_rounds" / "round_*_kept.jsonl"))]:
        train_sigs |= {signature(json.loads(l)) for l in open(f, encoding="utf-8")}
    have = [json.loads(l) for l in open(out, encoding="utf-8")] if out.exists() else []
    seen = {signature(r) for r in have}
    clients, lock = _clients(), threading.Lock()
    prompts, metas = make_prompts(a.target, seed=90000 + len(have))
    state = {"kept": len(have)}

    def work(i):
        if state["kept"] >= a.target:
            return
        c = clients[i % len(clients)]
        txt, used = call(c, GEN, prompts[i])
        if not txt:
            return
        rows = [r for r in map(normalize, parse_items(txt, dict(metas[i], gen_model=used, split="test_v2"))) if usable(r)]
        for r in rows:
            jt, _ = call(c, JUDGE, judge_prompt(r))
            r["judge"] = parse_judge(jt or "")
            r["judge_model"] = JUDGE
            ok = r["judge"] and min(r["judge"][k] for k in KEYS) >= 4
            sig = signature(r)
            with lock:
                if ok and sig not in train_sigs and sig not in seen and state["kept"] < a.target:
                    seen.add(sig)
                    state["kept"] += 1
                    with open(out, "a", encoding="utf-8") as f:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{i + 1}] kept total {state['kept']}", flush=True)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, range(len(prompts))))
    print("done", state["kept"])


if __name__ == "__main__":
    main()
