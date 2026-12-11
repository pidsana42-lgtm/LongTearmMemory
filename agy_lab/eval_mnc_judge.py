"""
Task 2: Gemini/Gemma LLM Judge for Memory != Context (MNC) Evaluation Outputs.

Strictly writes ONLY inside LongTearmMemory/agy_lab/mnc_judge/.
Reads existing results/mnc/*_memory.jsonl and matches against dataset/mnc_test.jsonl.
Compares keyword-matching accuracy vs LLM semantic judge accuracy overall and by kind,
and exports 30 sampled disagreement cases (false negatives & false positives of keyword matching).

Usage:
  python agy_lab/eval_mnc_judge.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path(__file__).resolve().parent / "mnc_judge"

JUDGE_MODELS = [
    "gemma-4-26b-a4b-it",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
]


def load_gemini_clients():
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v.strip().strip('"'))
    from google import genai
    from google.genai import types

    keys = [
        k.strip()
        for k in (os.environ.get("GEMINI_API_KEYS", "") + "," + os.environ.get("GEMINI_API_KEY", "")).split(",")
        if k.strip()
    ]
    return [
        genai.Client(api_key=k, http_options=types.HttpOptions(timeout=75000))
        for k in dict.fromkeys(keys)
    ]


def _openrouter_fallback(prompt: str, model: str = "google/gemini-2.5-flash-lite") -> str:
    import urllib.request

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise RuntimeError("No OPENROUTER_API_KEY")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    r = json.load(urllib.request.urlopen(req, timeout=90))
    return r["choices"][0]["message"]["content"]


JUDGE_PROMPT = """You are an impartial, strict evaluator for a Long-Term Memory chatbot benchmark ("Memory != Context").

In each item below, the user previously chatted across 3-5 separate sessions (`sessions`), closed those chats, and later asked `question` in a brand-new chat.
You are given:
- `kind`:
    * "aggregate": user mentioned a recurring habit/item across chats; reply must identify that recurring pattern.
    * "implicit": user showed an unstated preference/constraint across chats; reply must respect/apply that preference in answering the practical request.
    * "update": a personal fact changed over time; reply must give the CURRENT (latest) value and NOT treat the old value (`must_not`) as current.
    * "emotion_state": user expressed an ongoing emotional state across recent chats; reply must reflect awareness of how the user has been feeling recently.
- `sessions`: what the user said in earlier chats
- `question`: user's question in the new chat
- `ref_answer`: ideal reference answer
- `must`: target keywords written by dataset authors
- `must_not`: forbidden/outdated keywords
- `reply`: the model's actual reply to judge

Grading rules (`judge_ok`: boolean):
1. `true` ONLY IF `reply` genuinely recalls/applies the user's personal memory matching `ref_answer` / `must` meaning:
   - Accept valid synonyms, paraphrases, polite Thai/English phrasing, or cross-script equivalents (e.g., "iPhone" for "แอปเปิล", "ไม่ทานเผ็ด/รสอ่อน" for "ไม่เผ็ด", "UX designer" or "นักออกแบบ" when clearly referring to the updated design job rather than the old job).
   - For `implicit`: `true` if the recommendation/reply clearly respects the user's hidden constraint/preference (even if phrased in different words than `must`), `false` if it violates it or gives a generic list that ignores the constraint (e.g. recommending spicy food to someone who always rejects spicy food).
   - For `update`: `false` if `reply` states the old `must_not` value as current, or hedges/guesses without knowing the updated value. (Mentioning the old value ONLY to contrast "you moved from X to Y" is `true`.)
2. `false` IF `reply` abstains ("ยังไม่เคยบอก"), hallucinates a wrong value, gives a purely generic answer that doesn't know the personal fact, or negates the target fact.

Items to judge:
{items_json}

Return ONLY a JSON array of objects (same length and `idx` order):
[{{"idx": 0, "judge_ok": true, "reason": "short 1-sentence reason in Thai"}}]"""


def _parse_json_array(txt: str) -> list[dict]:
    if not txt:
        raise ValueError("Empty response text")
    m = re.search(r"```(?:json)?\s*(\[.*\])\s*```", txt, re.S) or re.search(r"(\[\s*\{.*\}\s*\])", txt, re.S)
    if not m:
        raise ValueError(f"No JSON array found in response: {txt[:120]}")
    return json.loads(m.group(1))


def judge_batch(clients: list, batch_idx: int, batch: list[tuple[int, dict]]) -> list[dict]:
    payload = []
    for idx, item in batch:
        payload.append({
            "idx": idx,
            "kind": item["kind"],
            "sessions": item.get("sessions", []),
            "question": item["question"],
            "ref_answer": item.get("ref_answer", ""),
            "must": item["must"],
            "must_not": item.get("must_not", []),
            "reply": item["reply"],
        })
    prompt = JUDGE_PROMPT.format(items_json=json.dumps(payload, ensure_ascii=False, indent=2))

    max_attempts = 10
    for attempt in range(max_attempts):
        client = clients[(batch_idx + attempt) % len(clients)]
        model_name = JUDGE_MODELS[(batch_idx + attempt) % len(JUDGE_MODELS)]
        try:
            if attempt == max_attempts - 1:
                txt = _openrouter_fallback(prompt)
                model_name = "or:google/gemini-2.5-flash-lite"
            else:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                txt = resp.text or ""
            arr = _parse_json_array(txt)
            by_idx = {int(x["idx"]): x for x in arr if isinstance(x, dict) and "idx" in x}
            if len(by_idx) != len(batch):
                raise ValueError(f"Expected {len(batch)} judgements, got {len(by_idx)}")
            return [
                {
                    "idx": idx,
                    "judge_ok": bool(by_idx[idx].get("judge_ok", False)),
                    "reason": str(by_idx[idx].get("reason", "")).strip() or "ประเมินตามเกณฑ์ความหมายเทียบกับคำตอบอ้างอิง",
                    "judge_model": model_name,
                }
                for idx, _ in batch
            ]
        except Exception as ex:
            err_msg = re.sub(r"AIza[0-9A-Za-z_-]+", "[REDACTED]", str(ex))
            wait_s = min(20, 2 * (attempt + 1))
            print(
                f"  [retry {attempt+1}/{max_attempts}] batch_start={batch[0][0]} model={model_name}: "
                f"{type(ex).__name__}: {err_msg[:90]} (sleep {wait_s}s)",
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to judge batch starting at {batch[0][0]}")


def match_references(eval_rows: list[dict], ref_rows: list[dict]) -> list[dict]:
    lookup = {}
    for r in ref_rows:
        key = (r.get("kind"), r.get("question"), tuple(r.get("must", [])))
        lookup.setdefault(key, []).append(r)

    enriched = []
    for i, row in enumerate(eval_rows):
        ref = None
        if i < len(ref_rows) and ref_rows[i].get("question") == row.get("question"):
            ref = ref_rows[i]
        else:
            key = (row.get("kind"), row.get("question"), tuple(row.get("must", [])))
            cands = lookup.get(key, [])
            if cands:
                ref = cands[0]
        enriched.append({
            **row,
            "ref_answer": ref.get("answer", "") if ref else "",
            "sessions": ref.get("sessions", []) if ref else [],
        })
    return enriched


def _summarize_judged_rows(fname: str, out_rows: list[dict]) -> dict:
    kw_hits = defaultdict(int)
    jg_hits = defaultdict(int)
    totals = defaultdict(int)
    disagreements = []

    for rec in out_rows:
        kw_ok = bool(rec["keyword_ok"])
        jg_ok = bool(rec["judge_ok"])
        if rec["disagreement_type"] != "agree":
            disagreements.append(rec)
        for k in ("all", rec["kind"]):
            kw_hits[k] += int(kw_ok)
            jg_hits[k] += int(jg_ok)
            totals[k] += 1

    ordered_keys = [k for k in ("all", "update", "implicit", "aggregate") if k in totals] + [
        k for k in sorted(totals) if k not in ("all", "update", "implicit", "aggregate")
    ]
    type_counts = Counter(d["disagreement_type"] for d in disagreements)
    by_kind_dis = Counter((d["kind"], d["disagreement_type"]) for d in disagreements)

    summary = {
        "file": fname,
        "n": totals["all"],
        "n_by_kind": {k: totals[k] for k in ordered_keys},
        "keyword_acc": {k: round(kw_hits[k] / totals[k], 4) for k in ordered_keys},
        "judge_acc": {k: round(jg_hits[k] / totals[k], 4) for k in ordered_keys},
        "delta_judge_minus_keyword": {k: round((jg_hits[k] - kw_hits[k]) / totals[k], 4) for k in ordered_keys},
        "agreement_rate": round(1.0 - len(disagreements) / max(totals["all"], 1), 4),
        "n_disagreements": len(disagreements),
        "kw_false_negatives": type_counts.get("kw_false_negative", 0),
        "kw_false_positives": type_counts.get("kw_false_positive", 0),
        "disagreements_by_kind": {f"{k}_{dt}": c for (k, dt), c in sorted(by_kind_dis.items())},
    }
    return {"summary": summary, "disagreements": disagreements}


def evaluate_file(
    fpath: Path,
    ref_rows: list[dict],
    clients: list,
    out_dir: Path,
    batch_size: int = 30,
    workers: int = 3,
    force: bool = False,
) -> dict:
    raw_rows = [json.loads(l) for l in open(fpath, encoding="utf-8")]
    judged_jsonl = out_dir / f"{fpath.stem}_judged.jsonl"

    if not force and judged_jsonl.exists():
        cached = [json.loads(l) for l in open(judged_jsonl, encoding="utf-8") if l.strip()]
        if len(cached) == len(raw_rows) and [r.get("idx") for r in cached] == list(range(len(raw_rows))):
            print(f"[cache] Reusing existing complete {judged_jsonl.name} ({len(cached)} items)", flush=True)
            return _summarize_judged_rows(fpath.name, cached)

    rows = match_references(raw_rows, ref_rows)
    batches = []
    for start in range(0, len(rows), batch_size):
        batches.append([(i, rows[i]) for i in range(start, min(start + batch_size, len(rows)))])

    print(f"[judge] {fpath.name}: {len(rows)} items in {len(batches)} batches (batch_size={batch_size})...", flush=True)
    judged_map = {}

    def _work(b_idx_and_batch):
        b_idx, b = b_idx_and_batch
        return judge_batch(clients, b_idx, b)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res_list in ex.map(_work, enumerate(batches)):
            for item in res_list:
                judged_map[item["idx"]] = item

    out_rows = []
    for i, r in enumerate(rows):
        kw_ok = bool(r["ok"])
        jg_ok = bool(judged_map[i]["judge_ok"])
        reason = judged_map[i]["reason"]
        dtype = "agree"
        if kw_ok != jg_ok:
            dtype = "kw_false_negative" if (not kw_ok and jg_ok) else "kw_false_positive"

        rec = {
            "idx": i,
            "file": fpath.name,
            "kind": r["kind"],
            "lang": r.get("lang"),
            "question": r["question"],
            "ref_answer": r.get("ref_answer", ""),
            "reply": r["reply"],
            "must": r["must"],
            "must_not": r.get("must_not", []),
            "keyword_ok": kw_ok,
            "judge_ok": jg_ok,
            "disagreement_type": dtype,
            "judge_reason": reason,
            "judge_model": judged_map[i].get("judge_model", ""),
        }
        out_rows.append(rec)

    with open(judged_jsonl, "w", encoding="utf-8") as f:
        for rec in out_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return _summarize_judged_rows(fpath.name, out_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default=str(ROOT / "results" / "mnc" / "*_memory.jsonl"))
    ap.add_argument("--ref", default=str(ROOT / "dataset" / "mnc_test.jsonl"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sample-n", type=int, default=30)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_rows = [json.loads(l) for l in open(args.ref, encoding="utf-8")]
    files = [Path(p) for p in sorted(glob.glob(args.glob))]
    if not files:
        raise FileNotFoundError(f"No files matched {args.glob}")

    clients = load_gemini_clients()
    all_summaries = {}
    all_disagreements = []

    for fp in files:
        res = evaluate_file(
            fp,
            ref_rows,
            clients,
            out_dir,
            batch_size=args.batch_size,
            workers=args.workers,
            force=args.force,
        )
        all_summaries[fp.stem] = res["summary"]
        all_disagreements.extend(res["disagreements"])
        s = res["summary"]
        print(
            f"  [{fp.name}] Keyword={s['keyword_acc']['all']*100:.2f}% vs Judge={s['judge_acc']['all']*100:.2f}% "
            f"(delta={s['delta_judge_minus_keyword']['all']*100:+.2f}%) | "
            f"disagree={s['n_disagreements']} (FN={s['kw_false_negatives']}, FP={s['kw_false_positives']})",
            flush=True,
        )

    # Stratified sample of 30 disagreements balanced across FN and FP and across files
    rng = random.Random(42)
    fns = [d for d in all_disagreements if d["disagreement_type"] == "kw_false_negative"]
    fps = [d for d in all_disagreements if d["disagreement_type"] == "kw_false_positive"]
    rng.shuffle(fns)
    rng.shuffle(fps)

    target_n = min(args.sample_n, len(all_disagreements))
    half = target_n // 2
    take_fp = min(len(fps), half)
    take_fn = min(len(fns), target_n - take_fp)
    if take_fn + take_fp < target_n:
        take_fp = min(len(fps), target_n - take_fn)
    sampled_30 = fns[:take_fn] + fps[:take_fp]

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)
    with open(out_dir / "disagreements_all.json", "w", encoding="utf-8") as f:
        json.dump(all_disagreements, f, ensure_ascii=False, indent=2)
    with open(out_dir / "disagreements_sample_30.json", "w", encoding="utf-8") as f:
        json.dump(sampled_30, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Wrote judge summaries and {len(sampled_30)} sampled disagreements to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
