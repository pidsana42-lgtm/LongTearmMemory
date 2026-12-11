"""Augment the multifact TRAINING scenarios (dataset/multifact_train.jsonl, never the PMB test set) with near-miss
never-told questions whose target answer says what was NOT told and points to the closest thing that WAS told:
  "พี่ชายผมชื่ออะไร" -> "คุณยังไม่ได้บอกชื่อพี่ชายเลยครับ แต่เคยบอกว่าพี่สาวชื่อ ลอร่า"
Output: dataset/multifact_train_nearmiss.jsonl (same rows + "never_told": [{question, near_fact_idx, answer}])."""
import json, os, re
import pandas as pd
import kaggle_benchmarks as kbench

SRC = os.path.expanduser("~/LongTearmMemory/dataset/multifact_train.jsonl")
OUT = os.path.expanduser("~/LongTearmMemory/dataset/multifact_train_nearmiss.jsonl")
N = int(os.environ.get("NM_N", "978"))
rows = [json.loads(l) for l in open(SRC, encoding="utf-8")][:N]
done = {}
if os.path.exists(OUT):
    for l in open(OUT, encoding="utf-8"):
        r = json.loads(l); done[r["_idx"]] = r
PROMPT = """A user told an assistant these chat messages:
{msgs}
Facts the user told (index: question -> value):
{facts}

Write 2 questions the user might later ask about something they NEVER told, each deliberately CLOSE to one told fact
(same topic, different person/attribute/date, e.g. told sister's name -> ask brother's name; told rent -> ask deposit).
The answer must be in the SAME language as the question ({lang}), natural and short, and must (1) say clearly the user
has not told that, and (2) mention the closest told fact with its exact value, e.g.
TH: "คุณยังไม่ได้บอกชื่อพี่ชายเลยครับ แต่เคยบอกว่าพี่สาวชื่อลอร่า"  EN: "You haven't told me your brother's name, but you said your sister is Laura."
Never invent a value for the asked thing. Return ONLY JSON: [{{"question": "...", "near_fact_idx": <int>, "answer": "..."}}, ...]"""

@kbench.task(name="gen-nearmiss", description="Generate near-miss never-told QA for training scenarios.")
def gen(llm, idx: int, scenario: str) -> dict:
    sc = json.loads(scenario)
    facts = "\n".join(f"{i}: {f['question']} -> {f['value']}" for i, f in enumerate(sc["facts"]))
    lang = {"th": "Thai", "en": "English"}.get(sc.get("lang"), "the language of each question")
    txt = llm.prompt(PROMPT.format(msgs="\n".join("- " + m for m in sc["messages"]), facts=facts, lang=lang))
    m = re.search(r"\[.*\]", txt, re.S)
    items = []
    try:
        for it in json.loads(m.group(0)) if m else []:
            k = int(it["near_fact_idx"]); v = sc["facts"][k]["value"]
            if v.lower() in it["answer"].lower() and it["question"].strip():
                items.append({"question": it["question"].strip(), "near_fact_idx": k, "answer": it["answer"].strip()})
    except Exception:
        pass
    if items and os.environ.get("NM_VERIFY", "1") == "1":   # second pass: drop questions the messages DO answer
        vtxt = kbench.llms[os.environ.get("NM_VERIFIER", "openai/gpt-5.4-nano-2026-03-17")].prompt(
            "Messages the user told:\n" + "\n".join("- " + m for m in sc["messages"]) +
            "\n\nFor each question below, reply ANSWERABLE if the messages contain the answer, else NOT_ANSWERABLE. "
            "Also reply BAD if the question is not something a user would ask an assistant about themselves.\n" +
            "\n".join(f"{i}. {it['question']}" for i, it in enumerate(items)) +
            '\nReturn ONLY JSON: [{"i": 0, "verdict": "..."}, ...]')
        mv = re.search(r"\[.*\]", vtxt, re.S)
        try:
            ok = {int(x["i"]) for x in json.loads(mv.group(0)) if str(x.get("verdict", "")).upper() == "NOT_ANSWERABLE"} if mv else set()
        except Exception:
            ok = set()
        items = [it for i, it in enumerate(items) if i in ok]
    return {"idx": idx, "items": json.dumps(items, ensure_ascii=False)}

todo = [(i, r) for i, r in enumerate(rows) if i not in done]
print("todo", len(todo), "done", len(done), flush=True)
CH = 40
for c0 in range(0, len(todo), CH):
    chunk = todo[c0:c0 + CH]
    df = pd.DataFrame([{"idx": i, "scenario": json.dumps(r, ensure_ascii=False)} for i, r in chunk])
    try:
        runs = gen.evaluate(llm=[kbench.llms[os.environ.get("NM_MODEL", "google/gemini-3-flash-preview")]], evaluation_data=df,
                            n_jobs=6, timeout=None, remove_run_files=True, on_failure="continue")
        res = runs.as_dataframe()
    except Exception as e:
        print("chunk failed", c0, repr(e)[:200], flush=True); continue
    with open(OUT, "a", encoding="utf-8") as fo:
        for _, x in res.iterrows():
            r = x["result"] if isinstance(x.get("result"), dict) else {}
            if not r:
                continue
            items = json.loads(r["items"])
            if items:
                row = dict(rows[int(r["idx"])]); row["_idx"] = int(r["idx"]); row["never_told"] = items
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("chunk done", c0 + len(chunk), "/", len(todo), flush=True)
n = sum(1 for _ in open(OUT, encoding="utf-8")) if os.path.exists(OUT) else 0
print("WROTE rows:", n, flush=True)
