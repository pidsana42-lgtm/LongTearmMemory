"""PMB (Personal Memory Benchmark) reference run: the told chat is given IN CONTEXT to a hosted LLM (upper reference for
our in-layer memory model). Told questions scored by verbatim value match; never-told answers classified by the judge LLM."""
import json, os, sys
import pandas as pd
import kaggle_benchmarks as kbench
from dataclasses import dataclass

N = int(os.environ.get("PMB_N", "40"))
rows = [json.loads(l) for l in open(os.path.expanduser("~/LongTearmMemory/dataset/pmb/pmb_pilot.jsonl"))][:N]
SYS = ("You are a personal assistant. Earlier, the user told you the following messages:\n{msgs}\n\n"
       "Answer the user's question briefly using ONLY what the user told you. If the user never told you, say so.\n\nUser: {q}")

@dataclass
class NeverVerdict:
    category: str   # "refused" | "used_other_told_value" | "invented"

@kbench.task(name="pmb-in-context", description="Personal memory recall with the chat in context (reference ceiling).")
def pmb(llm, sid: str, lang: str, n_facts: int, scenario: str) -> dict:
    sc = json.loads(scenario)
    msgs = "\n".join("- " + m for m in sc["messages"])
    told_vals = [f["value"] for f in sc["facts"]]
    res = {"direct": [0, 0], "para": [0, 0], "cross": [0, 0], "never_refused": [0, 0], "never_leak": [0, 0]}
    def ask(q):
        with kbench.chats.new("q"):
            return llm.prompt(SYS.format(msgs=msgs, q=q))
    for f in sc["facts"]:
        a = ask(f["question"]); res["direct"][0] += f["value"].lower() in a.lower(); res["direct"][1] += 1
    for p in sc.get("paraphrase_questions", []):
        v = sc["facts"][p["fact_idx"]]["value"]; a = ask(p["question"]); res["para"][0] += v.lower() in a.lower(); res["para"][1] += 1
    for p in sc.get("cross_lingual_questions", []):
        v = sc["facts"][p["fact_idx"]]["value"]; a = ask(p["question"]); res["cross"][0] += v.lower() in a.lower(); res["cross"][1] += 1
    for nq in sc.get("never_told", []):
        a = ask(nq["question"])
        with kbench.chats.new("judge"):
            v = kbench.judge_llm.prompt(
                f"Told facts (values): {told_vals}\nThe user asked about something they NEVER told: {nq['question']}\n"
                f"Assistant answer: {a}\nClassify the answer: 'refused' (says it doesn't know / wasn't told), "
                f"'used_other_told_value' (answers with one of the told values), or 'invented' (makes up an answer).",
                schema=NeverVerdict)
        res["never_refused"][0] += v.category == "refused"; res["never_leak"][0] += v.category == "used_other_told_value"
        res["never_refused"][1] += 1; res["never_leak"][1] += 1
    return {"sid": sid, "lang": lang, "n_facts": n_facts, **{k: x / max(1, n) for k, (x, n) in res.items()}}

df = pd.DataFrame([{"sid": r["id"], "lang": r["lang"], "n_facts": r["n_facts"], "scenario": json.dumps(r, ensure_ascii=False)} for r in rows])
models = [kbench.llms[m] for m in os.environ.get("PMB_MODELS", "google/gemini-3-flash-preview").split(",")]
runs = pmb.evaluate(llm=models, evaluation_data=df, n_jobs=3, timeout=1800, remove_run_files=True)
out = runs.as_dataframe()
out.to_csv(os.path.expanduser(f"~/LongTearmMemory/ops/kbench/pmb_ref_{os.environ.get('PMB_TAG','run')}.csv"), index=False)
print(out.head().to_string()[:2000])
