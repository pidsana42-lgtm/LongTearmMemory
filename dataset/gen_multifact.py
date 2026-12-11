"""Multi-fact memory data: realistic chat messages that pack SEVERAL personal facts, with one recall question per fact.

Why: v5b recalls one short template fact (~50%) but 2 facts drop to ~10-30% and natural multi-fact messages to 0/9,
while the same messages as text in the prompt give 67% (results/fusion_mem/textmem_v5b_*). Training so far asked
only 1-2 facts per episode, so overwriting earlier facts was never penalised.

Train scenarios come from gemma-4-26b-a4b-it, held-out test scenarios from gemma-4-31b-it (or 26b when 31b is overloaded; each scenario records gen_model) (unseen phrasings).

  python -m dataset.gen_multifact --split train --calls 400
  python -m dataset.gen_multifact --split test --calls 40
-> dataset/multifact_{split}.jsonl, one scenario per line:
  {"lang", "n", "messages": [...], "facts": [{"value", "question", "answer"}]}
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
from dataset.gen_assistant_templates import _clients  # noqa: E402

MODELS = {"train": ["gemma-4-26b-a4b-it"],
          "test": ["gemma-4-31b-it", "gemma-4-26b-a4b-it"]}   # 31b preferred (unseen phrasings); 26b when 31b is 503
N_CHOICES = [1, 2, 2, 3, 3, 4, 4, 5, 6, 8]
TOPICS = ["pets and plants", "family members", "work and coworkers", "software project setup", "travel plans",
          "health and allergies", "food preferences", "home and moving", "car and commute", "money and savings goals",
          "school and exams", "hobbies and sports", "shopping and orders", "appointments and dates", "friends",
          "gaming", "music and instruments", "a small business", "wedding or party planning", "gadgets and devices",
          "codes, ids and passwords-like strings (fake)", "gym and fitness", "books and shows", "a side project"]
STYLE = {"th": "casual Thai chat (ครับ/ค่ะ/นะ/อะ, sometimes an English word, sometimes rambling). No emojis.",
         "en": "casual English chat (contractions, sometimes lowercase, small talk mixed in). No emojis."}

PROMPT = """You write training data for a chatbot with long-term memory. Language: {lang}.
Write {k} different scenarios. In each scenario a user tells their assistant EXACTLY {n} distinct personal facts
in 1-3 chat messages ({style}). Topics to draw from: {topics}.
Facts must be specific and NOT guessable from common knowledge: names of people/pets/things, numbers, prices,
dates, places, versions, model names, preferences, allergies, ids. Several facts may share one message and be
mixed with small talk, the way people really type. Different facts must have different values.

For every fact give:
  "value": the exact short value as written in the messages (1-5 words, copied character for character)
  "question": a short first-person question the user would ask later to check the assistant remembers
              (e.g. "what's my cat's name?", "แมวผมชื่ออะไร"); it must NOT contain the value
  "answer": a short assistant reply that contains the value exactly

Return ONLY a JSON list:
[{{"messages": ["..."], "facts": [{{"value": "...", "question": "...", "answer": "..."}}]}}]"""


def valid(sc: dict, n: int) -> dict | None:
    msgs = [m.strip() for m in sc.get("messages", []) if isinstance(m, str) and m.strip()]
    if not 1 <= len(msgs) <= 3 or any(len(m) > 500 for m in msgs):
        return None
    text = " ".join(msgs).lower()
    facts, seen = [], set()
    for f in sc.get("facts", []):
        if not isinstance(f, dict):
            return None
        v, q, a = (str(f.get(x, "")).strip() for x in ("value", "question", "answer"))
        if not (1 <= len(v) <= 40 and q and a) or v.lower() in seen:
            return None
        if v.lower() not in text or v.lower() in q.lower() or v.lower() not in a.lower():
            return None
        seen.add(v.lower())
        facts.append({"value": v, "question": q, "answer": a})
    if len(facts) != n:
        return None
    return {"messages": msgs, "facts": facts}


def _openrouter(model: str, prompt: str) -> str:
    """OpenRouter chat completions (OpenAI-compatible); key from .env OPENROUTER_API_KEY. model: 'or:<id>'."""
    import os
    import urllib.request
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        for line in open(ROOT / ".env"):
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.strip().split("=", 1)[1].strip().strip('"')
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
                                 data=json.dumps({"model": model[3:], "messages": [{"role": "user", "content": prompt}]}).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=180))
    return r["choices"][0]["message"]["content"]


def _nvidia(model: str, prompt: str) -> str:
    """NVIDIA API catalog (OpenAI-compatible); key from .env NVIDIA_API_KEY. model: 'nv:<id>'.
    Reasoning models spend tokens before the answer, so max_tokens is generous."""
    import urllib.request
    import random as _r
    keys = [line.strip().split("=", 1)[1] for line in open(ROOT / ".env") if line.startswith("NVIDIA_API_KEY")]
    key = _r.choice(keys)   # several keys: spread requests (each key / model has its own rate limit)
    req = urllib.request.Request("https://integrate.api.nvidia.com/v1/chat/completions",
                                 data=json.dumps({"model": model[3:], "max_tokens": 8192, "temperature": 0.8,
                                                  "messages": [{"role": "user", "content": prompt}]}).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "Accept": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    return r["choices"][0]["message"]["content"] or ""


def call(client, models: list, lang: str, n: int, k: int, rng: random.Random) -> list:
    prompt = PROMPT.format(lang="Thai" if lang == "th" else "English", k=k, n=n, style=STYLE[lang],
                           topics=", ".join(rng.sample(TOPICS, 4)))
    for attempt in range(6):
        model = models[attempt % len(models)]   # alternate when one model is overloaded (503)
        try:
            txt = (_openrouter(model, prompt) if model.startswith("or:") else _nvidia(model, prompt)
                   if model.startswith("nv:") else client.models.generate_content(model=model, contents=prompt).text)
            m = re.search(r"```(?:json)?\s*(\[.*\])\s*```", txt, re.S) or re.search(r"(\[\s*\{.*\}\s*\])", txt, re.S)
            data = json.loads(m.group(1))
            out = [s for s in (valid(sc, n) for sc in data if isinstance(sc, dict)) if s]
            if not out:
                raise ValueError("no valid scenario")
            return [{"lang": lang, "n": n, "gen_model": model, **s} for s in out]
        except Exception as e:
            print(f"  retry {model} {lang} n={n}: {type(e).__name__} {str(e)[:100]}", flush=True)
            time.sleep(10 * (attempt + 1))
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=list(MODELS))
    ap.add_argument("--calls", type=int, default=400)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models", default="", help="override, comma list; 'or:<id>' = OpenRouter")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "dataset" / f"multifact_{a.split}.jsonl"
    models = a.models.split(",") if a.models else MODELS[a.split]
    clients = _clients()
    rng = random.Random(a.seed or (1 if a.split == "train" else 2))
    jobs = [(i, rng.choice(["th", "th", "en"]), rng.choice(N_CHOICES), random.Random(rng.random())) for i in range(a.calls)]
    lock, stats = threading.Lock(), {"ok": 0, "calls": 0}

    def work(job):
        i, lang, n, r = job
        res = call(clients[i % len(clients)], models, lang, n, a.k, r)
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                for s in res:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
            stats["ok"] += len(res)
            stats["calls"] += 1
            if stats["calls"] % 10 == 0:
                print(f"{a.split}: {stats['calls']}/{a.calls} calls, {stats['ok']} scenarios", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    print("done", a.split, stats, flush=True)


if __name__ == "__main__":
    main()
