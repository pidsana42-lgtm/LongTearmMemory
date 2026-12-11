"""
Generate 200 high-quality paired Thai-English personal fact statements
modeled after dataset/multifact_test_r2.jsonl for Task 1 (Cross-lingual layer & Wk study).

Outputs: LongTearmMemory/xling_lab/personal_facts_200.jsonl
  Each row: {
    "id": int,
    "subset": "pure_cross_script" | "multifact_r2",
    "category": str,
    "th": str,
    "en": str,
    "q_th": str,
    "q_en": str
  }
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
OUT_FILE = OUT_DIR / "personal_facts_200.jsonl"


def load_gemini_clients():
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v.strip().strip('"'))
    from google import genai
    keys = [
        k.strip()
        for k in (os.environ.get("GEMINI_API_KEYS", "") + "," + os.environ.get("GEMINI_API_KEY", "")).split(",")
        if k.strip()
    ]
    return [genai.Client(api_key=k) for k in dict.fromkeys(keys)]


PURE_CATEGORIES = [
    ("name_nickname", 15, "first name or Thai nickname transliterated in English vs Thai script, e.g. 'ฉันชื่อต้น' / 'My name is Ton', 'เพื่อนเรียกผมว่าบีม' / 'My friends call me Beam'"),
    ("food_allergy_diet", 15, "food/drug allergies or dietary restrictions, e.g. 'ฉันแพ้กุ้งอย่างรุนแรง' / 'I am severely allergic to shrimp', 'ผมไม่กินเนื้อวัว' / 'I do not eat beef'"),
    ("pet_animal", 15, "pet species, breed, or color, e.g. 'ที่บ้านฉันเลี้ยงแมวสีส้มสองตัว' / 'I have two orange cats at home', 'ผมเลี้ยงหมาพันธุ์โกลเด้นรีทรีฟเวอร์' / 'I own a Golden Retriever dog'"),
    ("location_district", 15, "home/office district, city, or province in Thai vs English, e.g. 'ออฟฟิศผมอยู่แถวสีลม' / 'My office is in the Silom area', 'บ้านเกิดฉันอยู่ที่เชียงใหม่' / 'My hometown is in Chiang Mai'"),
    ("job_profession", 15, "occupation, role, or field of work, e.g. 'ฉันทำงานเป็นเภสัชกรที่โรงพยาบาล' / 'I work as a pharmacist at a hospital', 'ผมเป็นวิศวกรโยธา' / 'I am a civil engineer'"),
    ("drink_food_pref", 15, "morning drink or favorite dish, e.g. 'ตอนเช้าผมชอบดื่มอเมริกาโน่เย็นไม่หวาน' / 'In the morning I like drinking unsweetened iced Americano', 'ของหวานจานโปรดของฉันคือข้าวเหนียวมะม่วง' / 'My favorite dessert is mango sticky rice'"),
    ("hobby_sport", 15, "regular hobby, musical instrument, or sport, e.g. 'วันเสาร์ผมไปตีแบดมินตันกับเพื่อนทุกสัปดาห์' / 'Every Saturday I play badminton with my friends', 'ฉันกำลังหัดเล่นเปียโนคลาสสิก' / 'I am learning to play classical piano'"),
    ("birth_schedule_habit", 15, "birth month, day of week schedule, or sleep habit written in words (no Arabic digits!), e.g. 'ฉันเกิดในเดือนพฤศจิกายน' / 'I was born in November', 'ผมเข้ายิมทุกเย็นวันพุธ' / 'I go to the gym every Wednesday evening'"),
    ("family_relationship", 10, "family members or marital/partner facts, e.g. 'น้องสาวของฉันเรียนคณะสถาปัตยกรรมศาสตร์' / 'My younger sister studies architecture', 'คุณแม่ของผมชอบปลูกกล้วยไม้' / 'My mother loves growing orchids'"),
    ("travel_health_misc", 10, "upcoming travel destination, blood-type/health habit, or fear/phobia, e.g. 'ปลายปีนี้ฉันวางแผนจะไปเที่ยวเกียวโต' / 'At the end of this year I plan to visit Kyoto', 'ผมกลัวความสูงมาก' / 'I am very afraid of heights'"),
]


def has_shared_ascii_alnum(th: str, en: str) -> bool:
    th_tokens = set(re.findall(r"[a-zA-Z0-9]+", th.lower()))
    en_tokens = set(re.findall(r"[a-zA-Z0-9]+", en.lower()))
    return bool(th_tokens & en_tokens)


def gen_pure_batch(client, cat_name: str, count: int, desc: str) -> list[dict]:
    prompt = f"""Generate {count + 4} DISTINCT, realistic first-person personal fact pairs in Thai ("th") and English ("en") with the EXACT same meaning, plus a short first-person follow-up question in Thai ("q_th") and English ("q_en") asking about that fact.

Category: {cat_name} — {desc}

STRICT RULES:
1. "th" MUST use 100% Thai script ONLY (NO English letters a-z, NO Arabic digits 0-9; write numbers in Thai words if needed, e.g. สอง, สาม).
2. "en" MUST use 100% English script ONLY (NO Thai characters, NO Arabic digits 0-9).
3. Every pair within this list must have a DIFFERENT specific value/entity (no duplicates!).
4. Keep sentences concise and natural (1 short chat sentence, ~5-15 words), casual first-person (ฉัน / ผม / หนู in Thai; I / my in English).
5. "q_th" and "q_en" must ask for the fact in first-person without containing the answer value.

Return ONLY a JSON array of objects with keys: "th", "en", "q_th", "q_en"."""
    resp = client.models.generate_content(model="gemini-3-flash-preview", contents=prompt)
    txt = resp.text
    m = re.search(r"```(?:json)?\s*(\[.*\])\s*```", txt, re.S) or re.search(r"(\[\s*\{.*\}\s*\])", txt, re.S)
    arr = json.loads(m.group(1))
    valid = []
    seen_en = set()
    for item in arr:
        th = str(item.get("th", "")).strip()
        en = str(item.get("en", "")).strip()
        q_th = str(item.get("q_th", "")).strip()
        q_en = str(item.get("q_en", "")).strip()
        if not (th and en and q_th and q_en):
            continue
        if re.search(r"[A-Za-z0-9]", th):
            continue
        if re.search(r"[\u0E00-\u0E7F0-9]", en):
            continue
        if has_shared_ascii_alnum(th, en):
            continue
        if en.lower() in seen_en:
            continue
        seen_en.add(en.lower())
        valid.append({
            "subset": "pure_cross_script",
            "category": cat_name,
            "th": th,
            "en": en,
            "q_th": q_th,
            "q_en": q_en,
        })
        if len(valid) >= count:
            break
    return valid


def gen_multifact_r2_pairs(clients: list, target: int = 60) -> list[dict]:
    r2_path = ROOT / "dataset" / "multifact_test_r2.jsonl"
    rows = [json.loads(l) for l in open(r2_path, encoding="utf-8")]
    # Sample 75 distinct (scenario, fact) items across TH and EN scenarios
    candidates = []
    seen_vals = set()
    for r in rows:
        for f in r.get("facts", []):
            val = str(f.get("value", "")).strip()
            if not val or val.lower() in seen_vals:
                continue
            seen_vals.add(val.lower())
            candidates.append({
                "orig_lang": r.get("lang", "th"),
                "value": val,
                "question": f["question"],
                "answer": f["answer"],
                "cross_q": f.get("forms", {}).get("cross", {}).get("q", ""),
            })
            break  # 1 fact per scenario for maximum diversity!
        if len(candidates) >= 76:
            break

    out = []
    batch_size = 20
    for b_idx in range(0, len(candidates), batch_size):
        batch = candidates[b_idx : b_idx + batch_size]
        client = clients[(b_idx // batch_size) % len(clients)]
        spec = "\n".join(
            f'{i+1}. fact_q="{c["question"]}" | fact_ans="{c["answer"]}" | value="{c["value"]}" | cross_q="{c["cross_q"]}"'
            for i, c in enumerate(batch)
        )
        prompt = f"""Convert each personal fact below (taken from a multi-fact user memory benchmark) into a natural, concise FIRST-PERSON statement in BOTH Thai ("th") and English ("en") with the exact same meaning, plus first-person questions ("q_th", "q_en").

Facts:
{spec}

Rules:
- Both "th" and "en" must be spoken by the user in first person (ผม/ฉัน/หนู and I/my), e.g., if fact_ans="คุณย้ายไปอยู่คอนโด The Tree สุขุมวิท", then th="ผมย้ายไปอยู่คอนโด เดอะทรี สุขุมวิท" or "ผมย้ายไปอยู่คอนโด The Tree สุขุมวิท" and en="I moved into The Tree Sukhumvit condo."
- Keep each statement to 1 short sentence stating ONLY that single fact.
- Return ONLY a JSON array of objects with keys: "th", "en", "q_th", "q_en"."""
        resp = client.models.generate_content(model="gemini-3-flash-preview", contents=prompt)
        txt = resp.text
        m = re.search(r"```(?:json)?\s*(\[.*\])\s*```", txt, re.S) or re.search(r"(\[\s*\{.*\}\s*\])", txt, re.S)
        arr = json.loads(m.group(1))
        for item in arr:
            th = str(item.get("th", "")).strip()
            en = str(item.get("en", "")).strip()
            q_th = str(item.get("q_th", "")).strip()
            q_en = str(item.get("q_en", "")).strip()
            if th and en and q_th and q_en:
                out.append({
                    "subset": "multifact_r2",
                    "category": "multifact_r2_sampled",
                    "th": th,
                    "en": en,
                    "q_th": q_th,
                    "q_en": q_en,
                })
                if len(out) >= target:
                    return out
    return out[:target]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clients = load_gemini_clients()
    all_pairs = []

    print("[1/2] Generating 140 pure cross-script personal fact pairs...", flush=True)
    for idx, (cat_name, count, desc) in enumerate(PURE_CATEGORIES):
        client = clients[idx % len(clients)]
        got = gen_pure_batch(client, cat_name, count, desc)
        while len(got) < count:
            extra = gen_pure_batch(client, cat_name, count - len(got), desc)
            existing = {x["en"].lower() for x in got}
            for e in extra:
                if e["en"].lower() not in existing:
                    got.append(e)
                    existing.add(e["en"].lower())
                if len(got) >= count:
                    break
        all_pairs.extend(got[:count])
        print(f"  {cat_name:24s}: {len(got[:count])}/{count} (total={len(all_pairs)})", flush=True)

    print("[2/2] Generating 60 multifact_test_r2 personal fact pairs...", flush=True)
    r2_pairs = gen_multifact_r2_pairs(clients, target=60)
    all_pairs.extend(r2_pairs)
    print(f"  multifact_r2_sampled    : {len(r2_pairs)}/60 (total={len(all_pairs)})", flush=True)

    assert len(all_pairs) == 200, f"Expected 200 pairs, got {len(all_pairs)}"
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for i, row in enumerate(all_pairs):
            row_out = {"id": i, **row}
            f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
    print(f"[DONE] Wrote {len(all_pairs)} pairs to {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
