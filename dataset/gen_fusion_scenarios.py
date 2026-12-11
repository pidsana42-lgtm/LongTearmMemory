"""v5d data: memory + the model's own knowledge working as ONE (general, coding, problem solving, many situations).

Gemma 4 writes scenarios from a random grid (domain x situation x language x style) so nothing repeats:
  user messages told earlier (memory), distractor messages, a later question that needs the remembered facts
  together with general knowledge, the recall note (what the user told me), and a checklist for judging answers.
Final training answers are NOT taken from Gemma: on Modal the frozen Qwen writes its own reasoning + answer with the
recall note in context (so no foreign knowledge is taught), then Gemma-26B judges it with the checklist.

  python -m dataset.gen_fusion_scenarios --n 900 --split train   # gemma-4-26b-a4b-it
  python -m dataset.gen_fusion_scenarios --n 150 --split test    # gemma-4-31b-it (held out)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import threading
import time

from dataset.gen_assistant_templates import ROOT, _clients

DOMAINS = [
    # coding / technical
    "Python coding (project stack, versions, style preferences)", "JavaScript / React web app", "SQL and databases",
    "Docker / deployment / servers", "debugging an error the user reported earlier", "Excel / Google Sheets formulas",
    "machine learning experiment setup", "mobile app (Flutter / Swift / Kotlin)", "Git workflow of the user's team",
    "Linux / shell scripting on the user's machine", "API integration for the user's business",
    # problem solving / daily life
    "cooking with allergies or diet", "fitness plan with an injury", "travel planning (dates, budget, companions)",
    "clothes / packing for weather at the destination", "personal budget and saving goal", "gift ideas for family members",
    "scheduling across time zones with clients", "writing an email in the user's preferred tone",
    "work meeting preparation (client, project)", "parenting (child's age, school, hobbies)", "pet care (species, age, health)",
    "home repair / appliances the user owns", "car maintenance (car model, mileage)", "gardening (plants the user has)",
    "language learning (current level, goal exam)", "studying / exam preparation (subject, exam date)",
    "music practice (instrument, level)", "book / movie / game recommendations from tastes",
    "event planning (wedding, birthday party)", "job interview / career change", "small online shop / marketing",
    "health habits (sleep, caffeine, medication schedule - general advice only)", "math / logic problem using user data",
    "commute and transport (where the user lives / works)", "renting / moving house",
]
SITUATIONS = {
    "use_memory": "the answer must adapt to 1 remembered fact",
    "multi_fact": "the answer must combine 2-3 remembered facts",
    "updated_fact": "the user changed a fact later; only the latest version is valid",
    "irrelevant_memory": "memory holds facts but the question is unrelated; answer normally, do NOT bring memory in",
    "missing_info": "the question needs a fact the user never told; say it is unknown and ask, or answer generally",
    "code_with_context": "write or fix code that must follow the remembered stack / versions / conventions / error",
    "calculation": "compute something (time, money, dates, quantities) from remembered numbers",
    "constraint_conflict": "a tempting default answer violates a remembered constraint (allergy, budget, deadline...)",
}
STYLES = ["short casual chat", "long rambling message", "formal request", "message with a typo or slang",
          "question asked days later in a new chat", "follow-up with a vague reference ('that project', 'my kid')"]

PROMPT = """Create {k} different MULTI-TURN training conversations for a personal assistant with long-term memory.
Language: {lang}. Domain: {domain}. Main situation: {sit} = {sit_desc}. User style: {style}.
Each conversation is a JSON object:
  "memory_sessions": 1-3 EARLIER chats, each a list of 1-4 USER messages with concrete realistic details
                     (names, versions, numbers, dates, preferences, constraints) plus 0-2 unrelated messages.
                     For updated_fact a later chat changes an earlier detail.
  "turns": 3-6 user turns of a NEW chat days later, each an object:
      "user": the user's message. Make the chat flow naturally: follow-ups on the previous answer ("then how about...",
              "make it faster", "and for my kid?"), new details given mid-chat that later turns must use, a correction,
              a short off-topic turn that needs no memory, coming back to the earlier topic, vague references.
      "recall_note": one short line, what I know from memory OR from earlier in this chat that matters for this turn
                     (say so when nothing relevant is known)
      "must_include": 0-4 short keywords/facts a correct reply must contain or respect
      "must_avoid": 0-3 keywords a correct reply must NOT contain (violated constraints, stale values)
      "reference_answer": a good concise reply (code in fenced blocks when needed)
Make the two conversations clearly different (people, numbers, sub-topics).
All user messages, notes and replies in {lang}. Return ONLY a JSON list."""


FALLBACK = {"gemma-4-26b-a4b-it": "gemini-3.1-flash-lite", "gemma-4-31b-it": "gemini-3.5-flash-lite"}


def parse_items(txt: str, meta: dict) -> list:
    """JSON list of conversations from a model reply (the LAST JSON block wins: reasoning models draft first)."""
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    cands = re.findall(r"```(?:json)?\s*(\[.*?\])\s*```", txt, re.S)
    cands = cands[::-1] + [m.group(1) for m in [re.search(r"(\[\s*\{.*\}\s*\])", txt, re.S)] if m]
    for c in cands:
        try:
            items = json.loads(c)
        except Exception:
            continue
        out = []
        for it in items if isinstance(items, list) else []:
            ts = it.get("turns") if isinstance(it, dict) else None
            if not (ts and it.get("memory_sessions") and isinstance(ts, list) and len(ts) >= 2 and
                    all(isinstance(t, dict) and t.get("user") and t.get("recall_note") for t in ts)):
                continue
            it.update(meta)
            out.append(it)
        if out:
            return out
    return []


def gen(client, model, rng):
    lang = "Thai" if rng.random() < 0.65 else "English"
    domain, (sit, desc), style = rng.choice(DOMAINS), rng.choice(list(SITUATIONS.items())), rng.choice(STYLES)
    prompt = PROMPT.format(k=2, lang=lang, domain=domain, sit=sit, sit_desc=desc, style=style)
    for attempt in range(6):
        try:
            use = model if attempt < 2 else FALLBACK[model]   # Gemma overloaded (503) -> per-split fallback model
            txt = client.models.generate_content(model=use, contents=prompt).text
            out = parse_items(txt, dict(lang=lang[:2].lower(), domain=domain, situation=sit, style=style, gen_model=use))
            if out:
                return out
            raise ValueError("no valid scenarios")
        except Exception as e:
            print(f"  retry {sit}/{domain[:30]}: {type(e).__name__} {str(e)[:100]}", flush=True)
            time.sleep(10)
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--split", default="train")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    model = "gemma-4-26b-a4b-it" if a.split == "train" else "gemma-4-31b-it"
    out = ROOT / "dataset" / f"fusion_{a.split}.jsonl"
    have = sum(1 for _ in open(out)) if out.exists() else 0
    clients = _clients()
    lock = threading.Lock()
    seed = 1000 if a.split == "train" else 9000
    calls = max(0, (a.n - have + 1) // 2)

    def work(i):
        rows = gen(clients[i % len(clients)], model, random.Random(seed + have + i))
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[{i + 1}/{calls}] +{len(rows)}", flush=True)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, range(calls)))
    print("done", sum(1 for _ in open(out)))


if __name__ == "__main__":
    main()
