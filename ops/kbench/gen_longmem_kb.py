"""LongMem-TH/EN test set, rendered with Kaggle Benchmarks LLM credits (default google/gemini-3-flash-preview).
Same programmatic, verifiable skeleton as ops/kaggle_longmem/gen_longmem.py (slots, values, sessions, updates, questions);
the LLM only writes each SESSION's messages (facts in natural words + filler chit-chat) in one call.
Every fact message must contain its exact value string, else the template sentence is used (counted).
Output: dataset/longmem_test.jsonl (+ longmem_stats.json). Resumable (per-user)."""
import json, os, re, sys, random
import pandas as pd
import kaggle_benchmarks as kbench
sys.path.insert(0, os.path.expanduser("~/LongTearmMemory/ops/kaggle_longmem"))
import gen_longmem as G

OUT = os.path.expanduser("~/LongTearmMemory/dataset/longmem_test.jsonl")
MODEL = os.environ.get("LM_MODEL", "google/gemini-3-flash-preview")
rng = random.Random(20261205)
users = [G.skeleton(lang, i, rng) for lang in ("th", "en") for i in range(G.N_USERS[lang])]
done = set()
if os.path.exists(OUT):
    done = {json.loads(l)["user_id"] for l in open(OUT, encoding="utf-8")}

PROMPT = """You write realistic chat messages that ONE user sends to their AI assistant during one chat session.
Language: {lang}. {style}
Write exactly {n} messages, in this order, one per item:
{items}
Rules: each message 1-2 sentences, casual and natural, varied wording, not all starting the same way.
For FACT items: convey that fact naturally (you may add a small feeling or detail), the message MUST contain the exact text in
<<...>> unchanged (without the brackets), and must not ask about it. For UPDATE items: make clear it changed / is new now.
For CHAT items: a message about the topic that mentions NO personal facts (no names, pets, family, job, city, numbers about the user).
Return ONLY a JSON list of {n} strings."""


@kbench.task(name="gen-longmem", description="Render one chat session of the LongMem test set.")
def render(llm, key: str, lang: str, items: str) -> dict:
    its = json.loads(items)
    lines = []
    for i, it in enumerate(its):
        if it[0] == "fact":
            sl = next(s for s in G.S if s["key"] == it[1])
            base = G.tmpl_fact(sl, lang, it[2], it[3])
            lines.append(f"{i + 1}. {'UPDATE' if it[3] else 'FACT'}: {base.replace(it[2], '<<' + it[2] + '>>')}")
        else:
            lines.append(f"{i + 1}. CHAT about: {it[1]}")
    style = ("Natural Thai as typed by a real Thai man (uses ผม / ครับ / นะ / อะ casually)." if lang == "th" else "Casual English.")
    txt = llm.prompt(PROMPT.format(lang="Thai" if lang == "th" else "English", style=style, n=len(its), items="\n".join(lines)))
    m = re.search(r"\[.*\]", txt, re.S)
    try:
        msgs = [str(x).strip() for x in json.loads(m.group(0))] if m else []
    except Exception:
        msgs = []
    return {"key": key, "msgs": json.dumps(msgs, ensure_ascii=False)}


_ALL = {k: kbench.llms[k] for k in list(kbench.llms.keys())}
print("models", list(_ALL), flush=True)
LLM = _ALL[MODEL]
todo = [u for u in users if u["user_id"] not in done]
print("users todo", len(todo), "done", len(done), flush=True)
st = {"fact": 0, "fallback": 0, "sessions": 0, "bad_sessions": 0}
for u in todo:
    rows = [{"key": f"{u['user_id']}|{si}", "lang": u["lang"], "items": json.dumps(s["items"], ensure_ascii=False)}
            for si, s in enumerate(u["sessions"])]
    try:
        runs = render.evaluate(llm=[LLM], evaluation_data=pd.DataFrame(rows), n_jobs=8, timeout=None,
                               remove_run_files=True, on_failure="continue")
        res = {x["result"]["key"]: json.loads(x["result"]["msgs"]) for _, x in runs.as_dataframe().iterrows()
               if isinstance(x.get("result"), dict) and x["result"]}
    except Exception as e:
        import traceback; traceback.print_exc(); print("user failed", u["user_id"], repr(e)[:200], flush=True); continue
    sess_out = []
    for si, s in enumerate(u["sessions"]):
        got = res.get(f"{u['user_id']}|{si}", [])
        st["sessions"] += 1
        if len(got) != len(s["items"]):
            st["bad_sessions"] += 1; got = [""] * len(s["items"])
        msgs = []
        for it, txt in zip(s["items"], got):
            if it[0] == "fact":
                st["fact"] += 1
                if it[2] not in txt or len(txt) > 400:
                    sl = next(x for x in G.S if x["key"] == it[1]); txt = G.tmpl_fact(sl, u["lang"], it[2], it[3]); st["fallback"] += 1
            elif not txt:
                continue
            msgs.append(txt)
        sess_out.append({"gap": s["gap"], "msgs": msgs})
    rec = {"user_id": u["user_id"], "lang": u["lang"], "n_sessions": u["n_sessions"], "sessions": sess_out,
           "questions": u["questions"], "gen_model": MODEL}
    with open(OUT, "a", encoding="utf-8") as fo:
        fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("user", u["user_id"], "sessions", len(sess_out), "stats", st, flush=True)
json.dump(st, open(OUT.replace(".jsonl", "_stats.json"), "w"), indent=1)
print("DONE", st, flush=True)
