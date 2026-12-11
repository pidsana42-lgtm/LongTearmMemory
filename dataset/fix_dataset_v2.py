"""
Dataset v2 fixes (in place on dataset/generated; original kept in dataset/generated_backup_v1):

1. Evidence: every event targeted by a trainable probe gets an explicit dated self-turn
   ("จดไว้หน่อยนะ วันที่ N: <summary> (<what> ที่<where>)") in the first session on/after
   the event day, so the answer actually exists in the chat fed into memory.
2. Day numbers: internal 0-based "วันที่ N" -> 1-based (วันที่ 0 -> วันที่ 1) in probe text,
   matching how chats say "วันแรก".
3. Perspective: answers to the user's own questions use "คุณ" (not เรา/ฉัน/ผม).
4. Absent probes: unified answer "คุณยังไม่เคยเล่าเรื่องนี้ให้ฟังเลยครับ" so the model learns to say it doesn't know.
5. Drop probes asked before the first session.

Run: python3 -m dataset.fix_dataset_v2   (idempotent: skips files already marked v2)
"""
from __future__ import annotations

import glob
import json
import re
import sys

ABSENT_ANSWER = "คุณยังไม่เคยเล่าเรื่องนี้ให้ฟังเลยครับ"
ABSENT_ACCEPT = ["ไม่เคยเล่า", "ไม่เคยบอก", "ไม่ทราบ", "จำไม่ได้"]
EVIDENCE_PREFIX = "จดไว้หน่อยนะ "
DAY_RE = re.compile(r"วันที่\s*(\d+)")


def shift_days(text: str) -> str:
    return DAY_RE.sub(lambda m: f"วันที่ {int(m.group(1)) + 1}", text)


def to_user_perspective(ans: str) -> str:
    ans = re.sub(r"^(เรา|ฉัน|ผม)(?!ไม่แน่ใจ)", "คุณ", ans.strip())
    ans = re.sub(r"ของ(ฉัน|ผม|เรา)", "ของคุณ", ans)
    return ans


def is_about_assistant(question: str) -> bool:
    return bool(re.search(r"คุณคือ|สร้างคุณ|ชื่อของคุณ|คุณเป็นใคร", question))


def evidence_text(ev: dict) -> str:
    det = ev.get("details") or {}
    extra = []
    if det.get("what"):
        extra.append(det["what"])
    if det.get("where"):
        extra.append(f"ที่{det['where']}")
    tail = f" ({' '.join(extra)})" if extra else ""
    return f"{EVIDENCE_PREFIX}วันที่ {ev['day'] + 1}: {ev['summary']}{tail}"


def fix_life(d: dict) -> dict:
    stats = {"evidence_added": 0, "absent": 0, "perspective": 0, "dropped": 0, "day_shift": 0}
    sessions = d["sessions"]
    events = {e["event_id"]: e for e in d["timeline"]}
    first_day = min((s["day"] for s in sessions), default=0)

    kept = []
    for p in d["probes"]:
        if p["day"] < first_day:
            stats["dropped"] += 1
            continue
        for k in ("question", "target_answer", "ground_truth"):
            new = shift_days(p[k])
            if new != p[k]:
                stats["day_shift"] += 1
            p[k] = new
        p["kept_details"] = [shift_days(x) for x in p.get("kept_details", [])]
        p["acceptable_answers"] = [shift_days(x) for x in p.get("acceptable_answers", [])]

        if p["q_type"] == "absent":
            p["target_answer"] = ABSENT_ANSWER
            p["ground_truth"] = ABSENT_ANSWER
            p["acceptable_answers"] = ABSENT_ACCEPT
            stats["absent"] += 1
        elif p["recall_label"] != "forgotten" and not is_about_assistant(p["question"]):
            for k in ("target_answer", "ground_truth"):
                new = to_user_perspective(p[k])
                if new != p[k]:
                    stats["perspective"] += 1
                p[k] = new
        kept.append(p)
    d["probes"] = kept

    # Explicit evidence turns for events of trainable probes
    needed = sorted(
        {e for p in kept if p["recall_label"] != "forgotten" and p["q_type"] != "absent" for e in p["target_events"] if e in events},
        key=lambda e: events[e]["day"],
    )
    for eid in needed:
        ev = events[eid]
        text = evidence_text(ev)
        if any(t["text"] == text for s in sessions for t in s["turns"]):
            continue
        target = next((s for s in sessions if s["day"] >= ev["day"]), sessions[-1])
        turns = target["turns"]
        turns.insert(0, {
            "turn_id": -1,
            "speaker": "self",
            "text": text,
            "refs": [eid],
            "is_probe": False,
        })
        for i, t in enumerate(turns):
            t["turn_id"] = i
        stats["evidence_added"] += 1

    d["meta"]["generator"] = d["meta"].get("generator", "") + "+fix_v2"
    return stats


def main(root: str = "dataset/generated") -> None:
    total = {}
    files = sorted(glob.glob(f"{root}/life_*.json"))
    for f in files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if "+fix_v2" in d["meta"].get("generator", ""):
            continue
        st = fix_life(d)
        for k, v in st.items():
            total[k] = total.get(k, 0) + v
        with open(f, "w", encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=2)
    print(f"fixed {len(files)} files: {total}")


if __name__ == "__main__":
    main(*sys.argv[1:])
