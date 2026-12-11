"""Memory != Context: episodes that a transcript (context) does NOT answer directly, but a real memory should.

Three kinds, each spread over several separate chats (sessions); the final question comes in a NEW chat with no
transcript, so only the memory state can help:

  aggregate : one thing is mentioned across 3-5 chats in different ways; the answer integrates them
              ("ordered a latte again", "my usual oat latte", ...) -> "what do I usually drink in the morning?"
  implicit  : a preference / habit is never stated, only shown (turns down spicy food 3 times) -> a request that must
              respect it ("recommend a dinner place") ; answer must contain the inferred keyword
  update    : a fact changes over time (moved Chiang Mai -> Bangkok); the question needs the LATEST value and the
              answer must not give the old one

  python -m dataset.gen_memory_not_context --split test --calls 40 --models nv:minimaxai/minimax-m3.1-flash
-> dataset/mnc_{split}.jsonl : {"kind", "lang", "sessions": [[msg, ...], ...], "question", "answer",
                               "must": [keywords, any one = correct], "must_not": [old / wrong values]}
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dataset.gen_multifact import _nvidia, _openrouter  # noqa: E402

KINDS = {
    "aggregate": "The user mentions ONE personal thing in 3-5 different chats, each time in different words and "
                 "mixed with other small talk (e.g. their morning drink, a recurring gym habit, a favourite artist). "
                 "No single message states the general fact. The question asks for the general pattern.",
    "implicit": "The user NEVER states a preference directly; across 3-4 chats their choices reveal it (e.g. keeps "
                "turning down spicy dishes, always picks window seats, always asks for vegetarian options). The "
                "question is a practical request where a good assistant must respect that preference without being told.",
    "update": "A personal fact CHANGES across 3-4 chats (e.g. moved city, switched job, new phone, changed diet). Early "
              "chats state the old value, a later chat states the new value. The question needs the CURRENT value.",
}
PROMPT = """You write evaluation data for a chatbot with long-term memory. Language: {lang}. Style: casual chat, no emojis.
Kind: {kind}. {desc}
Write {k} different episodes. Each episode:
  "sessions": 3-5 separate chats, each a list of 1-2 short user messages (only the user's messages)
  "question": asked later in a NEW chat (first person, must not repeat the key words of the answer)
  "answer": a short ideal assistant reply
  "must": 1-3 short keywords; a correct reply contains at least one (for implicit: the respected preference, e.g. "ไม่เผ็ด"/"mild")
  "must_not": 0-3 keywords a wrong reply would contain (for update: the OLD value)
Return ONLY a JSON list of episodes."""


def valid(e: dict, kind: str) -> dict | None:
    ss = e.get("sessions")
    if not isinstance(ss, list) or not 3 <= len(ss) <= 5:
        return None
    ss = [[m.strip() for m in s if isinstance(m, str) and m.strip()] for s in ss if isinstance(s, list)]
    if any(not s for s in ss):
        return None
    q, a = str(e.get("question", "")).strip(), str(e.get("answer", "")).strip()
    must = [m for m in e.get("must", []) if isinstance(m, str) and m.strip()]
    must_not = [m for m in e.get("must_not", []) if isinstance(m, str) and m.strip()]
    if not (q and a and must) or (kind == "update" and not must_not):
        return None
    if any(m.lower() in q.lower() for m in must):
        return None
    return {"sessions": ss, "question": q, "answer": a, "must": must, "must_not": must_not}


def call(model: str, kind: str, lang: str, k: int) -> list:
    prompt = PROMPT.format(lang="Thai" if lang == "th" else "English", kind=kind, desc=KINDS[kind], k=k)
    for attempt in range(4):
        try:
            if model.startswith("gm:"):   # Google AI Studio (Gemma) -- a different model family from the Nemotron train set
                from dataset.gen_multifact_forms import _gemini
                txt = _gemini()[hash(prompt) % len(_gemini())].models.generate_content(model=model[3:], contents=prompt).text
            else:
                txt = _openrouter(model, prompt) if model.startswith("or:") else _nvidia(model, prompt)
            m = re.search(r"```(?:json)?\s*(\[.*\])\s*```", txt, re.S) or re.search(r"(\[\s*\{.*\}\s*\])", txt, re.S)
            out = [v for v in (valid(e, kind) for e in json.loads(m.group(1)) if isinstance(e, dict)) if v]
            if not out:
                raise ValueError("no valid episode")
            return [{"kind": kind, "lang": lang, "gen_model": model, **e} for e in out]
        except Exception as ex:
            print(f"  retry {kind} {type(ex).__name__} {str(ex)[:90]}", flush=True)
            time.sleep(8 * (attempt + 1))
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--calls", type=int, default=30)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models", default="nv:nvidia/nemotron-3.5-bolt-e4b")
    a = ap.parse_args()
    out = ROOT / "dataset" / f"mnc_{a.split}.jsonl"
    rng = random.Random(7 if a.split == "test" else 8)
    jobs = [(rng.choice(list(KINDS)), rng.choice(["th", "th", "en"])) for _ in range(a.calls)]
    models = a.models.split(",")
    lock, st = threading.Lock(), {"ok": 0}

    def work(ij):
        i, (kind, lang) = ij
        res = call(models[i % len(models)], kind, lang, a.k)
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                for e in res:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            st["ok"] += len(res)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, enumerate(jobs)))
    print("done", a.split, st, flush=True)


if __name__ == "__main__":
    main()
