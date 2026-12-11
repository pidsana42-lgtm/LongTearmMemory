"""Invariance data: the SAME facts told again in different words (and once in the other language), values exact.

Meaning = what stays the same when the words change. With two tellings of one scenario we can train the memory so
that both tellings lead to the same recall (an invariance loss), forcing it to store meaning, not surface strings.

  python -m dataset.gen_multifact_retell --inp dataset/multifact_train_forms.jsonl --out dataset/multifact_train_retell.jsonl
adds to each scenario:  "retell": {"same_lang": [msgs], "other_lang": [msgs]}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dataset.gen_multifact import _nvidia, _openrouter  # noqa: E402

PROMPT = """A user told their assistant these chat messages:
{messages}

Values that must appear EXACTLY (character for character) in every retelling: {values}

Rewrite the SAME information twice, as the same user would type it on another day:
  "same_lang": 1-3 messages in {lang}, completely different wording, order and small talk (keep every value exact)
  "other_lang": 1-3 messages in {other} (translate the wording, but copy every value exactly as written above)
Return ONLY JSON: {{"same_lang": ["..."], "other_lang": ["..."]}}"""


def ok(msgs, values) -> bool:
    if not isinstance(msgs, list) or not 1 <= len(msgs) <= 3 or not all(isinstance(m, str) for m in msgs):
        return False
    t = " ".join(msgs).lower()
    return all(v.lower() in t for v in values)


def retell(sc: dict, model: str) -> dict | None:
    th = sc.get("lang") == "th"
    values = [f["value"] for f in sc["facts"]]
    prompt = PROMPT.format(messages="\n".join(f"- {m}" for m in sc["messages"]), values=json.dumps(values, ensure_ascii=False),
                           lang="Thai" if th else "English", other="English" if th else "Thai")
    for attempt in range(4):
        try:
            txt = _openrouter(model, prompt) if model.startswith("or:") else _nvidia(model, prompt)
            m = re.search(r"\{.*\}", txt, re.S)
            d = json.loads(m.group(0))
            r = {k: [x.strip() for x in d.get(k, [])] for k in ("same_lang", "other_lang") if ok(d.get(k), values)}
            if not r:
                raise ValueError("values not kept")
            return dict(sc, retell=r, retell_model=model)
        except Exception as e:
            print(f"  retry {type(e).__name__} {str(e)[:90]}", flush=True)
            time.sleep(6 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="nv:nvidia/nemotron-3-ultra-550b-a55b")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    data = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    seen = {json.dumps(json.loads(l)["messages"], ensure_ascii=False) for l in open(a.out, encoding="utf-8")} if Path(a.out).exists() else set()
    todo = [s for s in data if json.dumps(s["messages"], ensure_ascii=False) not in seen]
    models, lock, st = a.models.split(","), threading.Lock(), {"ok": 0, "n": 0}

    def work(i_sc):
        i, sc = i_sc
        r = retell(sc, models[i % len(models)])
        with lock:
            st["n"] += 1
            if r:
                st["ok"] += 1
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if st["n"] % 50 == 0:
                print(f"{st['n']}/{len(todo)} ok {st['ok']}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, enumerate(todo)))
    print("done", st, flush=True)


if __name__ == "__main__":
    main()
