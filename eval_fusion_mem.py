"""Memory-dependent fusion eval.

Only must_include items that appear in the EARLIER chats (or earlier turns of this chat) and NOT in the current
question are scored, so general knowledge cannot guess them. A turn counts as a hit when the reply (think + answer)
contains at least one such item. Every generation is returned for later LLM judging.

  from eval_fusion_mem import select, run_fusion_mem
  convs = select("dataset/fusion_test_all.jsonl", n=60)
  summary, rows = run_fusion_mem(w, convs, base=False, prefix=True)
"""
from __future__ import annotations

import json
import random
import re

PREFIX = {"th": "สิ่งที่ผู้ใช้เคยบอกไว้:", "en": "What the user told me before:", "mixed": "What the user told me before:"}


def mem_items(conv: dict, ti: int) -> list:
    prior = " ".join(m for s in conv["memory_sessions"] for m in s if isinstance(m, str))
    prior += " " + " ".join(t["user"] for t in conv["turns"][:ti] if isinstance(t.get("user"), str))
    prior, cur = prior.lower(), (conv["turns"][ti].get("user") or "").lower()
    return [k for k in (conv["turns"][ti].get("must_include") or [])
            if isinstance(k, str) and len(k.strip()) >= 2 and k.lower() in prior and k.lower() not in cur]


def select(path: str, n: int, seed: int = 11) -> list:
    te = [json.loads(l) for l in open(path, encoding="utf-8")]
    te = [c for c in te if any(mem_items(c, i) for i in range(min(4, len(c["turns"])))
                               if isinstance(c["turns"][i].get("user"), str))]
    random.Random(seed).shuffle(te)
    return te[:n]


def run_fusion_mem(w, convs: list, base: bool = False, prefix: bool = False, max_new_tokens: int = 96,
                   max_turns: int = 4, log=None) -> tuple[dict, list]:
    """base=True: original Qwen (memory bypassed, nothing written). prefix=True: start the think note with a cue."""
    from eval_nested import _feed
    rows, mem_hit, mem_tot, any_hit, any_tot, viol = [], 0, 0, 0, 0, 0
    for ci, conv in enumerate(convs):
        w.memory.reset_memory()
        w.think_prefix = PREFIX.get(conv.get("lang"), PREFIX["en"]) if prefix else ""
        if not base:
            for s in conv["memory_sessions"]:
                for m in s:
                    if isinstance(m, str):
                        _feed(w, m)
                w.end_session()
        for ti, t in enumerate(conv["turns"][:max_turns]):
            if not isinstance(t.get("user"), str):
                break
            w.bypass_memory = base
            ans = w.generate(t["user"], max_new_tokens=max_new_tokens, update_memory=False)
            think = "" if base else getattr(w, "last_think", "")
            full = (think + " " + ans).lower()
            mi = mem_items(conv, ti)
            items = [k for k in (t.get("must_include") or []) if isinstance(k, str) and k.strip()]
            hit = [k for k in mi if k.lower() in full]
            if mi:
                mem_tot += 1
                mem_hit += int(bool(hit))
            if items:
                any_tot += 1
                any_hit += int(any(k.lower() in full for k in items))
            v = [k for k in (t.get("must_avoid") or []) if isinstance(k, str) and len(k) > 2
                 and re.search(r"(?<![\w])" + re.escape(k.lower()) + r"(?![\w])", ans.lower())]
            viol += int(bool(v)) if items else 0
            rows.append({"conv": ci, "turn": ti, "domain": conv.get("domain"), "lang": conv.get("lang"),
                         "user": t["user"], "think": think, "answer": ans, "mem_items": mi, "mem_hit": hit,
                         "must_include": items, "must_avoid_hit": v, "reference_answer": t.get("reference_answer"),
                         "recall_note_ref": t.get("recall_note")})
            if not base:
                _feed(w, t["user"])
        if log:
            log(f"{ci + 1}/{len(convs)} mem {mem_hit}/{mem_tot}")
    w.bypass_memory = False
    w.think_prefix = ""
    return {"convs": len(convs), "mem_dependent_turns": mem_tot, "mem_recall": round(mem_hit / max(1, mem_tot), 3),
            "any_item": round(any_hit / max(1, any_tot), 3), "forbidden": round(viol / max(1, any_tot), 3)}, rows
