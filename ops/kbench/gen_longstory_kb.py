"""Long-Story Multi-Session Comprehension & Synthesis Dataset Generator (TH + EN).

Uses Kaggle Benchmarks LLM credits ($10/day) to generate rich, evolving 8-16 session user stories
(30-65 messages per story) paired with 4 verified question types:
  1. synthesis        - summarize / connect 3-5 events scattered across all sessions
  2. timeline_update  - track how a plan/decision/number changed from early -> late sessions
  3. specific_recall  - recall an exact detail buried in early sessions (1-3)
  4. never_told       - plausible near-miss question never mentioned in the story (abstention)

Output: dataset/longstory_multisession.jsonl (resumable by story_id)
        + dataset/longstory_multisession_stats.json
"""
import json
import os
import random
import re
import sys
import time
import pandas as pd
import kaggle_benchmarks as kbench

ROOT = os.path.expanduser("~/LongTearmMemory")
OUT = os.environ.get("LS_OUT", f"{ROOT}/dataset/longstory_multisession.jsonl")
MODEL = os.environ.get("LM_MODEL", "google/gemini-3.1-flash-lite-preview")
TARGET_N = int(os.environ.get("LS_TARGET_N", "400"))
BATCH_SIZE = int(os.environ.get("LS_BATCH", "12"))
N_JOBS = int(os.environ.get("LS_NJOBS", "6"))

THEMES = [
    ("opening a specialty coffee shop", "เปิดร้านกาแฟสเปเชียลตี้เล็กๆ"),
    ("building an indie game from scratch", "พัฒนาเกมอินดี้ด้วยตัวเอง"),
    ("renovating an old family house", "รีโนเวทบ้านเก่าของครอบครัว"),
    ("training for a first marathon", "ซ้อมวิ่งมาราธอนครั้งแรก"),
    ("launching a SaaS side project", "ทำโปรเจกต์ SaaS เสริมหลังเลิกงาน"),
    ("relocating to a new city for a job", "ย้ายไปอยู่จังหวัด/เมืองใหม่เพื่อเริ่มงานใหม่"),
    ("writing a debut sci-fi novel", "เขียนนิยายไซไฟเล่มแรก"),
    ("planning a 2-week Japan trip with friends", "วางแผนทริปญี่ปุ่น 2 สัปดาห์กับเพื่อน"),
    ("adopting and training a rescue dog", "รับเลี้ยงและฝึกหมาจร"),
    ("finishing a master's thesis under deadline", "ทำวิทยานิพนธ์ปริญญาโทให้ทันเดดไลน์"),
    ("switching careers from finance to AI engineering", "ย้ายสายงานจากไฟแนนซ์มาเป็นวิศวกร AI"),
    ("recovering from a knee injury and physical therapy", "ฟื้นฟูอาการบาดเจ็บหัวเข่าและทำกายภาพ"),
    ("building a home hydroponic vegetable garden", "ทำสวนผักไฮโดรโปนิกส์ที่บ้าน"),
    ("organizing a small community music festival", "จัดงานเทศกาลดนตรีเล็กๆ ในชุมชน"),
    ("starting a YouTube tech review channel", "เริ่มทำช่อง YouTube รีวิวเทคโนโลยี"),
    ("restoring a vintage motorcycle", "ซ่อมและบูรณะมอเตอร์ไซค์วินเทจ"),
    ("learning Japanese for JLPT N2", "เรียนภาษาญี่ปุ่นเตรียมสอบ JLPT N2"),
    ("managing a small e-commerce bakery brand", "ทำแบรนด์เบเกอรี่ขายออนไลน์"),
    ("designing a custom mechanical keyboard", "ออกแบบคีย์บอร์ดเมคานิคอลทำเอง"),
    ("preparing a startup seed pitch deck", "เตรียมพิทช์หาทุนรอบ Seed ให้สตาร์ตอัป"),
    ("caring for aging parents while working remotely", "ดูแลพ่อแม่สูงอายุควบคู่กับทำงานระยะไกล"),
    ("building a home solar & battery setup", "ติดตั้งระบบโซลาร์เซลล์และแบตเตอรี่ที่บ้าน"),
    ("training for a Muay Thai amateur bout", "ซ้อมมวยไทยเตรียมขึ้นชกสมัครเล่น"),
    ("running a weekend pop-up ramen stall", "เปิดร้านราเมงป๊อปอัปช่วงสุดสัปดาห์"),
]

PROMPT = """You are generating ONE realistic multi-session personal story dataset entry for training a long-term memory AI assistant.

Language: {lang_name} ({style})
Story theme: {theme}
Exact number of sessions: {n_sess} (spanning several weeks/months, with realistic time gaps)
Messages per session: 3 to 4 natural user chat messages (1-3 sentences each, casual first-person updates sent to an AI assistant).

Story & Quality Requirements:
1. Build a coherent, evolving narrative arc across ALL {n_sess} sessions:
   - Early sessions (1-3): introduce concrete specifics (names, numbers, dates, places, initial goal/budget/plan).
   - Middle sessions (4-{mid_hi}): introduce setbacks, compromises, new people/tools, and at least TWO clear updates/changes to earlier facts (e.g., budget revised, date postponed, partner/location changed).
   - Late sessions ({late_lo}-{n_sess}): show resolution, current status, and next milestone.
   - Mix in occasional casual chatter/feelings so it reads like real ongoing chat, NOT a bullet list.
2. Create 6 high-quality QA pairs + 2 never-told questions grounded STRICTLY in the sessions:
   - 2 "synthesis" questions requiring combining 3-5 facts across multiple sessions (e.g., overall progress summary, main obstacles & how they were solved, current full status). Include "must": 3-4 short exact keywords/phrases from the story that a good answer must contain.
   - 2 "timeline_update" questions asking about the CURRENT/UPDATED value of something that changed mid-story. Include "value" (exact final value substring) and "old_value" (exact superseded value substring).
   - 2 "specific_recall" questions asking for a concrete detail from sessions 1-3 that was NOT changed later. Include "value" (exact substring appearing verbatim in sessions 1-3).
   - 2 "never_told" questions: plausible questions closely related to the theme that were NEVER mentioned anywhere in any session (and whose answer cannot be inferred from the sessions).

Return ONLY valid JSON (no markdown fences, no commentary) with this EXACT schema:
{{
  "sessions": [
    {{"gap": 0, "msgs": ["msg1", "msg2", "msg3"]}},
    {{"gap": 2, "msgs": ["msg1", "msg2", "msg3", "msg4"]}}
  ],
  "qa": [
    {{"type": "synthesis", "question": "...", "answer": "...", "must": ["kw1", "kw2", "kw3"]}},
    {{"type": "timeline_update", "question": "...", "answer": "...", "value": "exact_new", "old_value": "exact_old"}},
    {{"type": "specific_recall", "question": "...", "answer": "...", "value": "exact_val"}}
  ],
  "never_told": [
    {{"question": "...", "topic": "short_label"}}
  ]
}}
"""


def _extract_json(txt: str):
    txt = txt.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _validate(obj: dict, min_sess: int) -> tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, "not_dict"
    sess = obj.get("sessions")
    qa = obj.get("qa")
    nt = obj.get("never_told")
    if not isinstance(sess, list) or len(sess) < min_sess:
        return False, f"few_sessions:{len(sess) if isinstance(sess, list) else 0}"
    clean_sess = []
    full_text = []
    for i, s in enumerate(sess):
        if not isinstance(s, dict) or not isinstance(s.get("msgs"), list):
            return False, "bad_session"
        msgs = [str(x).strip() for x in s["msgs"] if str(x).strip()]
        if len(msgs) < 2:
            return False, "short_session"
        gap = 0 if i == 0 else max(0, int(s.get("gap", 1) or 1))
        clean_sess.append({"gap": gap, "msgs": msgs})
        full_text.extend(msgs)
    joined = "\n".join(full_text).lower()
    if not isinstance(qa, list) or len(qa) < 4:
        return False, "few_qa"
    valid_qa = []
    types_seen = set()
    for q in qa:
        if not isinstance(q, dict):
            continue
        qt = str(q.get("type", "")).strip()
        qq = str(q.get("question", "")).strip()
        aa = str(q.get("answer", "")).strip()
        if not qq or not aa:
            continue
        if qt in ("specific_recall", "timeline_update"):
            val = str(q.get("value", "")).strip()
            if not val or val.lower() not in joined or val.lower() not in aa.lower():
                continue
            item = {"type": qt, "question": qq, "answer": aa, "value": val}
            if qt == "timeline_update" and q.get("old_value"):
                item["old_value"] = str(q["old_value"]).strip()
            valid_qa.append(item)
            types_seen.add(qt)
        elif qt == "synthesis":
            must = [str(x).strip() for x in (q.get("must") or []) if str(x).strip()]
            if len(must) < 2:
                continue
            valid_qa.append({"type": "synthesis", "question": qq, "answer": aa, "must": must})
            types_seen.add("synthesis")
    if "synthesis" not in types_seen or len(valid_qa) < 3:
        return False, f"bad_qa:{types_seen}:{len(valid_qa)}"
    valid_nt = []
    if isinstance(nt, list):
        for x in nt:
            if isinstance(x, dict) and str(x.get("question", "")).strip():
                valid_nt.append({"question": str(x["question"]).strip(), "topic": str(x.get("topic", "")).strip()})
    if not valid_nt:
        return False, "no_never_told"
    obj["sessions"] = clean_sess
    obj["qa"] = valid_qa
    obj["never_told"] = valid_nt
    return True, "ok"


@kbench.task(name="gen-longstory", description="Generate one long multi-session story with synthesis, updates, recall, and abstention QA.")
def gen_one(llm, story_id: str, lang: str, theme: str, n_sess: int) -> dict:
    style = (
        "Natural Thai as typed by a real Thai person (casual ผม/เรา + ครับ/นะ/อะ, realistic Thai names/places/baht)."
        if lang == "th"
        else "Natural casual English (realistic names, places, numbers, varied sentence openings)."
    )
    prompt = PROMPT.format(
        lang_name="Thai" if lang == "th" else "English",
        style=style,
        theme=theme,
        n_sess=n_sess,
        mid_hi=max(5, n_sess - 3),
        late_lo=max(6, n_sess - 2),
    )
    txt = llm.prompt(prompt)
    return {"story_id": story_id, "lang": lang, "theme": theme, "n_sess": int(n_sess), "raw": txt}


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            try:
                done.add(json.loads(line)["story_id"])
            except Exception:
                pass

    rng = random.Random(20261207)
    plan = []
    for idx in range(TARGET_N):
        lang = "th" if idx % 2 == 0 else "en"
        th_en, th_th = THEMES[idx % len(THEMES)]
        theme = th_th if lang == "th" else th_en
        n_sess = rng.choice([8, 10, 12, 14, 16])
        sid = f"ls_{lang}_{idx:04d}"
        if sid not in done:
            plan.append({"story_id": sid, "lang": lang, "theme": theme, "n_sess": n_sess})

    all_llms = {k: kbench.llms[k] for k in list(kbench.llms.keys())}
    if MODEL not in all_llms:
        print("Available models:", list(all_llms), flush=True)
        raise KeyError(f"Model {MODEL} not in kbench.llms")
    llm = all_llms[MODEL]
    print(f"[longstory] model={MODEL} done={len(done)} todo={len(plan)} target={TARGET_N}", flush=True)

    stats = {"ok": 0, "fail": 0, "reasons": {}, "total_sessions": 0, "total_msgs": 0, "total_qa": 0}
    for b0 in range(0, len(plan), BATCH_SIZE):
        batch = plan[b0:b0 + BATCH_SIZE]
        df = pd.DataFrame(batch)
        try:
            runs = gen_one.evaluate(
                llm=[llm],
                evaluation_data=df,
                n_jobs=min(N_JOBS, len(batch)),
                timeout=None,
                remove_run_files=True,
                on_failure="continue",
            )
            res_df = runs.as_dataframe()
        except Exception as e:
            print(f"[longstory] batch error: {repr(e)[:200]}", flush=True)
            continue

        for _, row in res_df.iterrows():
            r = row.get("result")
            if not isinstance(r, dict) or not r.get("raw"):
                stats["fail"] += 1
                stats["reasons"]["empty"] = stats["reasons"].get("empty", 0) + 1
                continue
            obj = _extract_json(r["raw"])
            ok, reason = _validate(obj, min_sess=max(6, int(r["n_sess"]) - 2))
            if not ok:
                stats["fail"] += 1
                stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1
                continue
            rec = {
                "story_id": r["story_id"],
                "lang": r["lang"],
                "theme": r["theme"],
                "n_sessions": len(obj["sessions"]),
                "n_msgs": sum(len(s["msgs"]) for s in obj["sessions"]),
                "sessions": obj["sessions"],
                "qa": obj["qa"],
                "never_told": obj["never_told"],
                "gen_model": MODEL,
            }
            with open(OUT, "a", encoding="utf-8") as fo:
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["ok"] += 1
            stats["total_sessions"] += rec["n_sessions"]
            stats["total_msgs"] += rec["n_msgs"]
            stats["total_qa"] += len(rec["qa"])

        print(f"[longstory] batch {b0//BATCH_SIZE + 1}: ok={stats['ok']} fail={stats['fail']} "
              f"msgs={stats['total_msgs']} qa={stats['total_qa']} reasons={stats['reasons']}", flush=True)

    with open(OUT.replace(".jsonl", "_stats.json"), "w", encoding="utf-8") as fs:
        json.dump(stats, fs, indent=2, ensure_ascii=False)
    print("DONE", stats, flush=True)


if __name__ == "__main__":
    main()
