"""
Rewrite the explicit evidence turns added by fix_dataset_v2 ("จดไว้หน่อยนะ วันที่ N: ...")
into natural first-person chat messages with Gemini, keeping every fact and the day number.

Run: python3 -m dataset.naturalize_evidence [--workers 4]
Idempotent: only turns still starting with "จดไว้หน่อยนะ" are rewritten; failures keep the original text.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import json
import os
from pathlib import Path
import re
import threading
import time

from google import genai
from pydantic import BaseModel

from .fix_dataset_v2 import EVIDENCE_PREFIX
from .llm_generator import DEFAULT_MODELS, call_structured, load_env_file

_lock = threading.Lock()


class Rewrite(BaseModel):
    idx: int
    text: str


class RewriteBatch(BaseModel):
    items: list[Rewrite]


def build_prompt(d: dict, items: list[dict]) -> str:
    persona = d["persona"]
    people = {p["person_id"]: p.get("name", p["person_id"]) for p in persona.get("people", [])}
    style = [t["text"] for s in d["sessions"] for t in s["turns"]
             if t["speaker"] == "self" and not t["text"].startswith(EVIDENCE_PREFIX)][:3]
    lines = []
    for it in items:
        lines.append(
            f'- idx={it["idx"]} | day={it["day"]} | คุยกับ={people.get(it["interlocutor"], it["interlocutor"])} | ข้อเท็จจริง="{it["fact"]}"'
        )
    return f"""คุณกำลังเขียนข้อความแชทภาษาไทยของตัวละคร "{persona['name']}" (อาชีพ {persona['occupation']})
ตัวอย่างสไตล์การพูดของตัวละคร:
{chr(10).join('  > ' + s for s in style)}

แปลงข้อเท็จจริงแต่ละข้อด้านล่างให้เป็น "ข้อความแชท 1 ข้อความ" ที่ตัวละครพิมพ์เล่าให้คู่สนทนาฟังอย่างเป็นธรรมชาติ
กฎ:
1. ต้องมีคำว่า "วันที่ <day>" ตรงตัว (เช่น "วันนี้วันที่ 6 ..." หรือ "เมื่อวันที่ 6 ...") ใช้เลข day ตามที่ให้ห้ามเปลี่ยน
2. ต้องเก็บรายละเอียดสำคัญครบ โดยเฉพาะต้องเขียนชื่อคนตรงตัวทุกชื่อที่อยู่ในข้อเท็จจริง (ห้ามแทนด้วย "เรา"/"เขา"): ชื่อคน สถานที่ สิ่งของ สิ่งที่ชอบ/ไม่ชอบ ฯลฯ ห้ามตัดทิ้ง ห้ามแต่งข้อมูลใหม่ที่ขัดแย้ง
3. ใช้สรรพนามและหางเสียงตามสไตล์ตัวละคร เล่าแบบบุรุษที่ 1 เป็นประโยคบอกเล่า ไม่ใช่คำถาม 1-2 ประโยค
4. ห้ามขึ้นต้นด้วย "จดไว้"
ข้อเท็จจริง:
{chr(10).join(lines)}

ตอบเป็น JSON items ที่มี idx เดิมและ text ใหม่ ครบทุกข้อ"""


def process(path: str, api_keys: list[str], pos: int, models: list[str]) -> dict:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    items, refs = [], {}
    for s in d["sessions"]:
        for t in s["turns"]:
            if t["speaker"] == "self" and t["text"].startswith(EVIDENCE_PREFIX):
                m = re.match(rf"{EVIDENCE_PREFIX}วันที่ (\d+): (.*)", t["text"])
                if not m:
                    continue
                idx = len(items)
                names = [p.get("name", "") for p in d["persona"].get("people", []) if p.get("name") and p["name"] in m.group(2)]
                items.append({"idx": idx, "day": int(m.group(1)), "fact": m.group(2), "interlocutor": s["interlocutor"], "names": names})
                refs[idx] = t
    if not items:
        return {"file": path, "ok": 0, "kept": 0}

    client = genai.Client(api_key=api_keys[pos % len(api_keys)])
    ok = kept = 0
    pending = items
    fails = 0
    for _attempt in range(8):
        if not pending:
            break
        try:
            batch, _ = call_structured(client, models, build_prompt(d, pending), RewriteBatch)
        except Exception as e:  # transient 503/429 -> wait and retry; keep originals if it never works
            fails += 1
            print(f"[warn] {path} try {fails}: {str(e)[:120]}", flush=True)
            if fails >= 6:
                break
            time.sleep(30 * fails)
            continue
        got = {r.idx: r.text.strip() for r in batch.items}
        retry = []
        for it in pending:
            txt = got.get(it["idx"], "")
            names_ok = all(n in txt for n in it["names"])
            if names_ok and f"วันที่ {it['day']}" in txt and not txt.startswith("จดไว้") and not txt.rstrip().endswith("?") and len(txt) > 10:
                refs[it["idx"]]["text"] = txt
                ok += 1
            else:
                retry.append(it)
        pending = retry
    kept = len(pending)
    with _lock:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=2)
    return {"file": path, "ok": ok, "kept": kept}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset/generated")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    load_env_file(Path(__file__).resolve().parent.parent / ".env")
    keys_raw = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY") or ""
    api_keys = [k.strip() for k in keys_raw.split(",") if k.strip()]
    if not api_keys:
        raise SystemExit("GEMINI_API_KEYS / GEMINI_API_KEY not found")
    files = sorted(glob.glob(f"{args.root}/life_*.json"))
    tot_ok = tot_kept = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process, f, api_keys, i, DEFAULT_MODELS) for i, f in enumerate(files)]
        for n, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            tot_ok += r["ok"]
            tot_kept += r["kept"]
            if n % 10 == 0 or r["kept"]:
                print(f"[{n}/{len(files)}] {r}", flush=True)
    print(f"DONE rewritten={tot_ok} kept_original={tot_kept}")


if __name__ == "__main__":
    main()
