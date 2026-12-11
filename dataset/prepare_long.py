"""Step 2 (local, free): long-horizon data for the memory model.

1) LoCoMo -> our episode format (evaluation only). 10 very long two-person conversations (~19 sessions, ~400
   messages each) with ~200 questions: 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial
   (not answerable from the conversation). Messages are written as "Name (date): text"; the gap between sessions
   (days) drives the memory's forgetting.
2) Long lives from our multi-turn data: K short conversations of DIFFERENT domains are chained into one user's life
   (all their earlier chats, in random order, with day gaps), then a new chat asks the FIRST turn of M of them
   (first turns depend only on memory, not on chat history). Train lives use train conversations, test lives use
   only the held-out test conversations.

  python -m dataset.prepare_long
  -> dataset/long/locomo_eval.jsonl, long_lives_train.jsonl, long_lives_test.jsonl
"""
from __future__ import annotations

import glob
import json
import random
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "long"


def _date(s: str):
    s = re.sub(r"\s+", " ", s.strip())
    for fmt in ("%I:%M %p on %d %B, %Y", "%H:%M on %d %B, %Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def locomo():
    data = json.load(open(ROOT / "external" / "locomo__locomo10.json", encoding="utf-8"))
    eps = []
    for x in data:
        c = x["conversation"]
        keys = sorted((k for k in c if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))
        sessions, prev = [], None
        for k in keys:
            when = c.get(f"{k}_date_time", "")
            d = _date(when)
            gap = max(0, (d - prev).days) if d and prev else 0
            prev = d or prev
            day = d.strftime("%d %b %Y") if d else when
            msgs = [f"{t['speaker']} ({day}): {t['text']}" for t in c[k] if t.get("text")]
            sessions.append({"msgs": msgs, "gap": gap, "date": when})
        qa = []
        for q in x["qa"]:
            if q.get("category") == 5:   # adversarial: not answerable from the conversation
                qa.append({"q": q["question"], "a": None, "category": 5, "adversarial_answer": q.get("adversarial_answer")})
            else:
                qa.append({"q": q["question"], "a": str(q.get("answer")), "category": q.get("category"),
                           "evidence": q.get("evidence")})
        eps.append({"sample_id": x.get("sample_id"), "speakers": [c.get("speaker_a"), c.get("speaker_b")],
                    "sessions": sessions, "qa": qa})
    return eps


def _first_turn_needs_memory(r) -> bool:
    n = (r["turns"][0].get("recall_note") or "").lower()
    return not any(w in n for w in ("nothing relevant", "no memory", "ไม่มีข้อมูล", "ไม่ต้องใช้", "not needed", "none"))


def lives(convs: list, n_lives: int, k_range=(8, 14), m_range=(4, 8), seed=0):
    rng = random.Random(seed)
    pool = [r for r in convs if _first_turn_needs_memory(r)]
    out = []
    for _ in range(n_lives):
        lang = rng.choice(["th", "th", "en"])
        cand = [r for r in pool if r["lang"] == lang] or pool
        picked, domains = [], set()
        for r in rng.sample(cand, min(len(cand), 200)):
            if r["domain"] not in domains:
                picked.append(r)
                domains.add(r["domain"])
            if len(picked) >= rng.randint(*k_range):
                break
        chats = [(i, s) for i, r in enumerate(picked) for s in r["memory_sessions"]]
        rng.shuffle(chats)
        sessions = [{"msgs": s, "gap": rng.choice([0, 1, 1, 2, 3, 7]), "from": i} for i, s in chats]
        asked = rng.sample(range(len(picked)), min(len(picked), rng.randint(*m_range)))
        turns = [dict(picked[i]["turns"][0], from_conv=i, domain=picked[i]["domain"]) for i in asked]
        out.append({"lang": lang, "n_convs": len(picked), "n_sessions": len(sessions),
                    "n_messages": sum(len(s["msgs"]) for s in sessions), "sessions": sessions,
                    "final_gap": rng.choice([1, 3, 7, 14]), "turns": turns})
    return out


def main():
    OUT.mkdir(exist_ok=True)
    lo = locomo()
    with open(OUT / "locomo_eval.jsonl", "w", encoding="utf-8") as f:
        for e in lo:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"LoCoMo: {len(lo)} conversations, {sum(len(e['sessions']) for e in lo)} sessions, "
          f"{sum(len(s['msgs']) for e in lo for s in e['sessions'])} messages, {sum(len(e['qa']) for e in lo)} questions")
    tr = [json.loads(l) for f in [ROOT / "fusion_train_v2.jsonl", *sorted(glob.glob(str(ROOT / "fusion_rounds" / "round_*_kept.jsonl")))]
          for l in open(f, encoding="utf-8")]
    te = [json.loads(l) for f in [ROOT / "fusion_test.jsonl", ROOT / "fusion_test_v2.jsonl"] if f.exists()
          for l in open(f, encoding="utf-8")]
    for r in te:   # the first test file predates normalisation
        from dataset.fusion_v2 import normalize
        normalize(r)
    L_tr, L_te = lives(tr, 2000, seed=1), lives(te, 60, k_range=(6, 10), m_range=(4, 6), seed=2)
    for name, L in (("long_lives_train", L_tr), ("long_lives_test", L_te)):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for e in L:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        n = len(L)
        print(f"{name}: {n} lives | convs/life {sum(e['n_convs'] for e in L) / n:.1f} | sessions/life "
              f"{sum(e['n_sessions'] for e in L) / n:.1f} | messages/life {sum(e['n_messages'] for e in L) / n:.1f} | "
              f"questions {sum(len(e['turns']) for e in L)}")


if __name__ == "__main__":
    main()
