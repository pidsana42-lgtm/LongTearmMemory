"""Make the assistant (secretary) data sound like real users: Gemma 4 rewrites every memory kind's templates
into many natural chat phrasings (casual Thai with particles / slang / mixed English, or casual English) and adds
new realistic contexts. Placeholders {c} (context) and {v} (value) must survive, so values stay exact.

Train templates come from gemma-4-26b-a4b-it, held-out (check) templates from gemma-4-31b-it -> the check measures
phrasings the model never trained on.

  python -m dataset.gen_assistant_templates            # writes dataset/assistant_templates.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "dataset" / "assistant_templates.json"
MODELS = {"train": "gemma-4-26b-a4b-it", "test": "gemma-4-31b-it"}
FIELDS = {"says": 14, "asks": 10, "upd": 6, "pending": 5, "forget": 5}
NO_CTX_EXPAND = {"place"}   # value format depends on the context


def _clients():
    for line in open(ROOT / ".env"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v.strip().strip('"'))
    from google import genai
    keys = [k.strip() for k in (os.environ.get("GEMINI_API_KEYS", "") + "," + os.environ["GEMINI_API_KEY"]).split(",") if k.strip()]
    return [genai.Client(api_key=k) for k in dict.fromkeys(keys)]


PROMPT = """You write training data for a personal-assistant chatbot that has long-term memory.
Language: {lang}. Memory kind: "{key}". Example contexts: {ctx}.
Existing templates (placeholders: {{c}} = the context phrase, {{v}} = the exact value):
{examples}

Write NEW, varied, realistic messages a real user would type to their assistant in chat - {style}
Return ONLY JSON with these keys:
  "says": {n_says} messages telling the assistant the value (must contain {{c}} and {{v}} exactly once each)
  "asks": {n_asks} questions asking for it later (must contain {{c}}, must NOT contain {{v}})
  "upd": {n_upd} messages correcting / changing it to a new value (contain {{c}} and {{v}})
  "pending": {n_pending} messages saying the value is not known yet (contain {{c}}, no {{v}})
  "forget": {n_forget} messages telling the assistant to delete / stop remembering it (contain {{c}}, no {{v}})
  "contexts": 8 NEW context phrases of the same kind (plain text, no placeholders, same grammatical role as the examples)
Keep {{v}} as a separate token (spaces around it if natural). Never invent the value itself."""

STYLE = {"th": "casual Thai chat: mix of ครับ/ค่ะ/นะ/อะ/จ้า, short or rambling, sometimes with an English word, "
               "sometimes starting with context like 'เมื่อกี้' or 'เออ'. No emojis.",
         "en": "casual English chat: short, lowercase sometimes, contractions, sometimes with a reason or small talk. No emojis."}


def _ok(field, t):
    if not isinstance(t, str) or "{c}" not in t or t.count("{c}") != 1 or len(t) > 200:
        return False
    has_v = "{v}" in t
    if field in ("says", "upd"):
        return t.count("{v}") == 1
    return not has_v and "{" not in t.replace("{c}", "")


def gen(client, model, lang, k):
    ex = {f: k[f][:3] for f in FIELDS}
    prompt = PROMPT.format(lang="Thai" if lang == "th" else "English", key=k["key"],
                           ctx=", ".join(k["ctx_train"][:4]), examples=json.dumps(ex, ensure_ascii=False, indent=1),
                           style=STYLE[lang], **{f"n_{f}": n for f, n in FIELDS.items()})
    for attempt in range(6):
        try:
            r = client.models.generate_content(model=model, contents=prompt)
            txt = r.text
            m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.S) or re.search(r"(\{\s*\"says\".*\})", txt, re.S)
            d = json.loads(m.group(1))
            out = {f: sorted({t.strip() for t in d.get(f, []) if _ok(f, t.strip())}) for f in FIELDS}
            if sum(len(v) for v in out.values()) < 15:   # mostly invalid -> keep a sample to debug, retry
                (ROOT / "dataset" / f"_gemma_bad_{lang}_{k['key']}.txt").write_text(txt[:4000])
                raise ValueError(f"only {sum(len(v) for v in out.values())} valid templates")
            if k["key"] not in NO_CTX_EXPAND:
                out["contexts"] = sorted({c.strip() for c in d.get("contexts", [])
                                          if isinstance(c, str) and 1 < len(c.strip()) < 60 and "{" not in c})
            return out
        except Exception as e:
            print(f"  retry {model} {lang}/{k['key']}: {type(e).__name__} {str(e)[:120]}", flush=True)
            time.sleep(20 * (attempt + 1))
    return None


def main():
    from assistant_facts import kinds_en, kinds_th
    from personal_facts import ValuePools
    import threading
    from concurrent.futures import ThreadPoolExecutor
    clients = _clients()
    print("keys", len(clients), flush=True)
    V = ValuePools("train")
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    jobs = [(f"{split}/{lang}/{k['key']}", model, lang, k) for split, model in MODELS.items()
            for lang, kinds in (("th", kinds_th(V)), ("en", kinds_en())) for k in kinds]
    jobs = [j for j in jobs if j[0] not in res]
    lock = threading.Lock()

    def work(i_job):
        i, (key, model, lang, k) = i_job
        out = gen(clients[i % len(clients)], model, lang, k)
        with lock:
            if out:
                res[key] = out
                OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
            print(key, {f: len(v) for f, v in out.items()} if out else "FAILED", flush=True)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(work, enumerate(jobs)))
    print("done", len(res))


if __name__ == "__main__":
    main()
