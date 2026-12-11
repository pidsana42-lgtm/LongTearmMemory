"""Add DIFFERENT question forms to every multi-fact scenario, so memory is trained / tested on meaning, not on
copying the sentence it was told:

  paraphrase : same fact, different words and sentence structure ("ทะเบียนรถผมคืออะไร" -> "ป้ายรถที่ผมขับเลขอะไรนะ")
  cross      : asked in the OTHER language (told in Thai -> asked in English, and vice versa)
  indirect   : the fact is needed to answer a practical request but is never named
               ("พรุ่งนี้จะเติมน้ำมัน ต้องเลือกหัวจ่ายไหน" -> E20)

Each form has its own answer that contains the exact value (values stay exact, wording does not).

  python -m dataset.gen_multifact_forms --inp dataset/multifact_train_r1.jsonl --out dataset/multifact_train_forms.jsonl \
      --models nv:nvidia/nemotron-3-ultra-550b-a55b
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

FORMS = ("paraphrase", "cross", "indirect")
PROMPT = """A user told their assistant these chat messages:
{messages}

Facts the assistant should remember (value = exact text from the messages):
{facts}

For EVERY fact write three new questions the user might ask later, each with a short assistant answer that contains
the value EXACTLY as written above:
  "paraphrase": same fact asked with different words and sentence structure than the messages (do not reuse the
                message's phrasing; same language as the messages)
  "cross": asked in {other} instead of {lang}
  "indirect": a practical request where the assistant must USE the fact without the user naming it
              (e.g. fact "allergic to shrimp" -> "what should I avoid ordering at the seafood place tonight?")
Every question is typed BY THE USER about themselves (first person: ผม/หนู/ฉัน, I/my), never "your"/"คุณ".
None of the questions may contain the value. Return ONLY JSON, one object per fact in the same order:
[{{"paraphrase": {{"q": "...", "a": "..."}}, "cross": {{"q": "...", "a": "..."}}, "indirect": {{"q": "...", "a": "..."}}}}]"""


_GM: list = []


def _gemini() -> list:
    if not _GM:
        from dataset.gen_assistant_templates import _clients
        _GM.extend(_clients())
    return _GM


def _ok(form: dict, v: str) -> bool:
    if not isinstance(form, dict):
        return False
    q, a = str(form.get("q", "")).strip(), str(form.get("a", "")).strip()
    return bool(q and a) and v.lower() not in q.lower() and v.lower() in a.lower() and len(q) < 300


def enrich(sc: dict, model: str) -> dict | None:
    th = sc.get("lang") == "th"
    prompt = PROMPT.format(messages="\n".join(f"- {m}" for m in sc["messages"]),
                           facts="\n".join(f"{i + 1}. value: {f['value']} (asked as: {f['question']})"
                                           for i, f in enumerate(sc["facts"])),
                           lang="Thai" if th else "English", other="English" if th else "Thai")
    for attempt in range(4):
        try:
            if model.startswith("gm:"):   # Google AI Studio (Gemma), keys from .env
                txt = _gemini()[hash(prompt) % len(_gemini())].models.generate_content(model=model[3:], contents=prompt).text
            else:
                txt = _openrouter(model, prompt) if model.startswith("or:") else _nvidia(model, prompt)
            m = re.search(r"```(?:json)?\s*(\[.*\])\s*```", txt, re.S) or re.search(r"(\[\s*\{.*\}\s*\])", txt, re.S)
            data = json.loads(m.group(1))
            if len(data) != len(sc["facts"]):
                raise ValueError("fact count mismatch")
            out = dict(sc, form_model=model)
            out["facts"] = []
            for f, d in zip(sc["facts"], data):
                f = dict(f)
                f["forms"] = {k: {"q": d[k]["q"].strip(), "a": d[k]["a"].strip()} for k in FORMS
                              if isinstance(d, dict) and _ok(d.get(k), f["value"])}
                out["facts"].append(f)
            return out
        except Exception as e:
            print(f"  retry {type(e).__name__} {str(e)[:90]}", flush=True)
            time.sleep(8 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="nv:nvidia/nemotron-3-ultra-550b-a55b")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    data = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    done = set()
    if Path(a.out).exists():
        done = {json.dumps(json.loads(l)["messages"], ensure_ascii=False) for l in open(a.out, encoding="utf-8")}
    todo = [s for s in data if json.dumps(s["messages"], ensure_ascii=False) not in done]
    models = a.models.split(",")
    lock, st = threading.Lock(), {"ok": 0, "n": 0}

    def work(i_sc):
        i, sc = i_sc
        r = enrich(sc, models[i % len(models)])
        with lock:
            st["n"] += 1
            if r:
                st["ok"] += 1
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if st["n"] % 25 == 0:
                print(f"{st['n']}/{len(todo)} ok {st['ok']}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, enumerate(todo)))
    print("done", st, flush=True)


if __name__ == "__main__":
    main()
