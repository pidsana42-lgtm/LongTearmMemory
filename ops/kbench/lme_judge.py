"""LLM judge for LongMemEval hypotheses (Kaggle Benchmarks credits). Prompt follows the LongMemEval paper's judge:
yes/no on whether the response contains the gold answer; knowledge-update accepts the updated answer even if the old one
is also mentioned; temporal allows off-by-one days; abstention (_abs) questions are correct iff the response says the
information is unavailable/unknown. Run (exec trick): IN=<file.jsonl> python3 -c "exec(open('lme_judge.py').read())" """
import json, os, re
import pandas as pd
import kaggle_benchmarks as kbench
IN = os.environ["IN"]; OUT = IN.replace(".jsonl", ".judged.jsonl")
MODEL = os.environ.get("J_MODEL", "google/gemini-3-flash-preview")
_ALL = {k: kbench.llms[k] for k in list(kbench.llms.keys())}; LLM = _ALL[MODEL]
rows = [json.loads(l) for l in open(IN)]
done = {json.loads(l)["question_id"] for l in open(OUT)} if os.path.exists(OUT) else set()


def prompt(r):
    if "_abs" in r["question_id"]:
        return (f"I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the "
                f"model correctly identifies the question as unanswerable (says it does not know / was not told / lacks the "
                f"information). Answer no otherwise.\n\nQuestion: {r['question']}\n\nExplanation: {r['answer']}\n\n"
                f"Model Response: {r['hypothesis']}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only.")
    extra = {"knowledge-update": " If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.",
             "temporal-reasoning": " Do not penalize off-by-one errors for the number of days.",
             "single-session-preference": " The rubric describes the desired personalized response; answer yes if the response satisfies it."}.get(r["question_type"], "")
    return (f"I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains "
            f"the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the "
            f"intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of "
            f"the information required by the answer, answer no.{extra}\n\nQuestion: {r['question']}\n\nCorrect Answer: {r['answer']}\n\n"
            f"Model Response: {r['hypothesis']}\n\nIs the model response correct? Answer yes or no only.")


@kbench.task(name="lme-judge", description="LongMemEval yes/no judge")
def judge(llm, qid: str, p: str) -> dict:
    return {"qid": qid, "v": llm.prompt(p)}


todo = [r for r in rows if r["question_id"] not in done]
for c in range(0, len(todo), 60):
    ch = todo[c:c + 60]
    df = pd.DataFrame([{"qid": r["question_id"], "p": prompt(r)} for r in ch])
    runs = judge.evaluate(llm=[LLM], evaluation_data=df, n_jobs=8, timeout=None, remove_run_files=True, on_failure="continue")
    res = {x["result"]["qid"]: x["result"]["v"] for _, x in runs.as_dataframe().iterrows() if isinstance(x.get("result"), dict) and x["result"]}
    with open(OUT, "a") as fo:
        for r in ch:
            if r["question_id"] in res:
                r = dict(r, judge=res[r["question_id"]], correct="yes" in res[r["question_id"]].strip().lower()[:5])
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
J = [json.loads(l) for l in open(OUT)]
by = {}
for r in J:
    k = r["question_type"] + ("_abs" if "_abs" in r["question_id"] else "")
    by.setdefault(k, []).append(r["correct"])
summ = {k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(by.items())}
summ["overall"] = [round(sum(r["correct"] for r in J) / max(1, len(J)), 3), len(J)]
print("[judge]", IN.split("/")[-1], json.dumps(summ), flush=True)
json.dump(summ, open(IN.replace(".jsonl", ".summary.json"), "w"), indent=1)
