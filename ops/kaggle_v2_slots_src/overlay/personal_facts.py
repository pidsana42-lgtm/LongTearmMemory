"""v5b/v6 data fix: personal facts with REAL Thai words as values and many relation types.

Why (local test of v5, 2026-11-26): v5 recalled codes / occupations / provinces, but
  * copied real Thai words wrongly  (ลูกชิ้น -> ลูกเล่น, พิมพ์ลดา -> บอมพท์ลดา, ทุเรียน -> garbage)
  * said "never told" for relations it was told (แฟนผมชื่อ..., หมาที่บ้าน...)
Training values were mostly random strings / random syllables / short fixed lists and only 8 relation kinds.
Here: ~30 relations x several say/ask templates, values = real names and words (Thai Wikipedia titles and answer
spans from iapp, plus hand lists), held-out value pools for the check (iapp test split).
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import re

from train_v3 import FILLERS, FOODS, NEVER_TOLD, PETS, PROVINCES

PREP = Path(__file__).resolve().parent / "dataset" / "external" / "prepared"
_THAI = re.compile(r"^[฀-๿]+$")

FRUITS = ["ทุเรียน", "มังคุด", "เงาะ", "ลำไย", "ลิ้นจี่", "มะม่วง", "สับปะรด", "แตงโม", "มะละกอ", "ส้มโอ", "ฝรั่ง", "ชมพู่",
          "กล้วย", "องุ่น", "สตรอว์เบอร์รี", "แอปเปิล", "ลองกอง", "ละมุด", "น้อยหน่า", "ขนุน", "มะพร้าว", "ส้มเขียวหวาน"]
DRINKS = ["ชาเย็น", "กาแฟดำ", "ลาเต้", "ชาเขียว", "โกโก้", "น้ำมะพร้าว", "โอเลี้ยง", "ชามะนาว", "นมสด", "น้ำส้มคั้น", "มัทฉะ"]
SPORTS = ["แบดมินตัน", "ฟุตบอล", "บาสเกตบอล", "วอลเลย์บอล", "ว่ายน้ำ", "มวยไทย", "เทนนิส", "ปิงปอง", "วิ่งมาราธอน", "โยคะ",
          "ปั่นจักรยาน", "ปีนผา", "ตะกร้อ", "กอล์ฟ"]
HOBBIES = ["ถ่ายรูป", "วาดรูป", "เล่นกีตาร์", "ปลูกต้นไม้", "อ่านนิยาย", "ทำขนม", "เล่นเกม", "ตกปลา", "ถักไหมพรม", "ร้องเพลง",
           "ดูดาว", "เขียนบล็อก", "เย็บผ้า", "ต่อเลโก้"]
OBJECT_WORDS = ["ลูกชิ้น", "ข้าวปั้น", "ขนมปัง", "เต้าหู้", "มะขาม", "ถั่วแดง", "ซาลาเปา", "โมจิ", "บัวลอย", "ทองหยิบ", "ข้าวตู",
                "ส้มจี๊ด", "กะทิ", "พริกไทย", "ปลาทู", "ไข่ตุ๋น", "เมฆ", "ดาวเหนือ", "สายไหม", "ลูกตาล", "ถุงเงิน", "ก้อนหิน",
                "หมอก", "ทับทิม", "มะตูม", "งาดำ", "ฟักทอง", "แตงกวา", "หัวไชเท้า", "ชาไทย"]
BRANDS = ["โตโยต้า", "ฮอนด้า", "มาสด้า", "นิสสัน", "อีซูซุ", "ฟอร์ด", "บีวายดี", "เทสลา", "มิตซูบิชิ", "ซูซูกิ"]
PHONES = ["ไอโฟน", "ซัมซุง", "ออปโป้", "วีโว่", "เสี่ยวหมี่", "หัวเว่ย", "เรียลมี", "พิกเซล"]
COUNTRIES = ["ญี่ปุ่น", "เกาหลีใต้", "ไต้หวัน", "เวียดนาม", "ลาว", "สิงคโปร์", "ฝรั่งเศส", "อิตาลี", "สวิตเซอร์แลนด์",
             "ออสเตรเลีย", "นิวซีแลนด์", "อียิปต์", "ตุรกี", "ไอซ์แลนด์", "เปรู", "โมร็อกโก"]
BLOOD = ["เอ", "บี", "โอ", "เอบี"]
MONTHS = ["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม",
          "พฤศจิกายน", "ธันวาคม"]


def in_test_partition(v: str, mod: int = 10) -> bool:
    """Values are split by hash: 1/mod of each value space appears only in the check, never in training."""
    import zlib
    return zlib.crc32(str(v).encode("utf-8")) % mod == 0


class ValuePools:
    """Real Thai person names and words from iapp (train split for training, test split for the held-out check)."""

    def __init__(self, split: str):
        self.test = split != "train"
        f = PREP / f"iapp_{'train' if split == 'train' else 'test'}.jsonl"
        names, words = set(), set()
        if f.exists():
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                first = r.get("title", "").split(" ")[0].strip()
                if _THAI.match(first) and 2 <= len(first) <= 12:
                    names.add(first)
                a = str(r.get("a", "")).strip()
                if _THAI.match(a) and 2 <= len(a) <= 14:
                    words.add(a)
        if split != "train":   # the check never uses a name / word that training can draw
            tr = ValuePools("train")
            names -= set(tr.names)
            words -= set(tr.words)
        self.names = sorted(names) or ["พิมพ์ลดา", "กันตภณ", "ณัฐชา"]
        self.words = sorted(words) or list(OBJECT_WORDS)
        # disjoint hand lists: train uses even, check uses odd indices (values never seen in training)
        par = 0 if split == "train" else 1
        self.objects = OBJECT_WORDS[par::2]
        self.fruits = FRUITS[par::2]

    def name(self, rng):  # real names, sometimes syllable-made
        return rng.choice(self.names)

    def word(self, rng):
        return rng.choice(self.objects) if rng.random() < 0.5 else rng.choice(self.words)


def _rel(key, says, asks, ans, val):
    return {"key": key, "says": says, "asks": asks, "ans": ans, "val": val}


def relations(V: ValuePools):
    """(key, say templates, ask templates, answer template, value sampler). {v}=value, {p}=pet kind."""
    R = [
        _rel("partner", ["แฟนผมชื่อ{v}", "ผมคบกับ{v}มาได้สองปีแล้ว", "ตอนนี้ผมมีแฟนแล้วนะ ชื่อ{v}"],
             ["แฟนผมชื่ออะไร", "ผมคบกับใครอยู่", "คุณจำชื่อแฟนผมได้ไหม"], "แฟนของคุณชื่อ{v}ครับ", V.name),
        _rel("mother", ["แม่ผมชื่อ{v}", "คุณแม่ของผมชื่อ{v}ครับ"], ["แม่ผมชื่ออะไร", "คุณแม่ของผมชื่ออะไรนะ"],
             "คุณแม่ของคุณชื่อ{v}ครับ", V.name),
        _rel("father", ["พ่อผมชื่อ{v}", "คุณพ่อของผมชื่อ{v}"], ["พ่อผมชื่ออะไร", "คุณพ่อผมชื่ออะไรนะ"],
             "คุณพ่อของคุณชื่อ{v}ครับ", V.name),
        _rel("sibling", ["น้องสาวผมชื่อ{v}", "ผมมีน้องสาวชื่อ{v}"], ["น้องสาวผมชื่ออะไร"], "น้องสาวของคุณชื่อ{v}ครับ", V.name),
        _rel("bestfriend", ["เพื่อนสนิทผมชื่อ{v}", "ผมสนิทกับ{v}ที่สุด"], ["เพื่อนสนิทผมชื่ออะไร", "ผมสนิทกับใครที่สุด"],
             "เพื่อนสนิทของคุณชื่อ{v}ครับ", V.name),
        _rel("boss", ["หัวหน้าผมชื่อ{v}", "เจ้านายผมชื่อ{v} ดุมาก"], ["หัวหน้าผมชื่ออะไร", "เจ้านายผมชื่ออะไร"],
             "หัวหน้าของคุณชื่อ{v}ครับ", V.name),
        _rel("teacher", ["ครูประจำชั้นผมชื่อ{v}"], ["ครูประจำชั้นผมชื่ออะไร"], "ครูประจำชั้นของคุณชื่อ{v}ครับ", V.name),
        _rel("pet", ["{p}ที่บ้านผมชื่อ{v}", "ผมเพิ่งรับ{p}มาเลี้ยง ตั้งชื่อว่า{v}", "ผมเลี้ยง{p}ชื่อ{v}"],
             ["{p}ที่บ้านผมชื่ออะไร", "{p}ของผมชื่ออะไร", "{p}ที่ผมเลี้ยงชื่ออะไรนะ"], "{p}ของคุณชื่อ{v}ครับ", V.word),
        _rel("nickname", ["ชื่อเล่นผมคือ{v}", "เพื่อนๆ เรียกผมว่า{v}"], ["ชื่อเล่นผมคืออะไร", "เพื่อนเรียกผมว่าอะไร"],
             "ชื่อเล่นของคุณคือ{v}ครับ", V.word),
        _rel("fruit", ["ผลไม้ที่ผมชอบที่สุดคือ{v}", "ผมชอบกิน{v}มากที่สุด"], ["ผลไม้ที่ผมชอบที่สุดคืออะไร", "ผมชอบกินผลไม้อะไร"],
             "ผลไม้ที่คุณชอบที่สุดคือ{v}ครับ", lambda r: r.choice(V.fruits)),
        _rel("food", ["อาหารจานโปรดของผมคือ{v}", "ผมกิน{v}ได้ทุกวัน"], ["อาหารจานโปรดของผมคืออะไร"],
             "อาหารจานโปรดของคุณคือ{v}ครับ", lambda r: r.choice(FOODS)),
        _rel("drink", ["ผมดื่ม{v}ทุกเช้า", "เครื่องดื่มที่ผมชอบคือ{v}"], ["ผมดื่มอะไรทุกเช้า", "เครื่องดื่มที่ผมชอบคืออะไร"],
             "คุณชอบดื่ม{v}ครับ", lambda r: r.choice(DRINKS)),
        _rel("sport", ["กีฬาที่ผมเล่นประจำคือ{v}", "ผมเล่น{v}ทุกเย็น"], ["ผมเล่นกีฬาอะไร", "กีฬาที่ผมเล่นประจำคืออะไร"],
             "คุณเล่น{v}ครับ", lambda r: r.choice(SPORTS)),
        _rel("hobby", ["งานอดิเรกของผมคือ{v}", "ว่างๆ ผมชอบ{v}"], ["งานอดิเรกของผมคืออะไร", "ว่างๆ ผมชอบทำอะไร"],
             "งานอดิเรกของคุณคือ{v}ครับ", lambda r: r.choice(HOBBIES)),
        _rel("birthplace", ["ผมเกิดที่จังหวัด{v}", "บ้านเกิดผมอยู่{v}"], ["ผมเกิดที่จังหวัดอะไร", "บ้านเกิดผมอยู่ที่ไหน"],
             "คุณเกิดที่จังหวัด{v}ครับ", lambda r: r.choice(PROVINCES)),
        _rel("trip", ["ปีหน้าผมจะไปเที่ยว{v}", "ผมอยากไป{v}มากที่สุด"], ["ปีหน้าผมจะไปเที่ยวประเทศอะไร", "ผมอยากไปประเทศไหนที่สุด"],
             "คุณจะไปเที่ยว{v}ครับ", lambda r: r.choice(COUNTRIES)),
        _rel("car", ["ผมขับรถยี่ห้อ{v}", "รถของผมเป็นรถ{v}"], ["ผมขับรถยี่ห้ออะไร", "รถของผมยี่ห้ออะไร"],
             "คุณขับรถ{v}ครับ", lambda r: r.choice(BRANDS)),
        _rel("phone", ["ผมใช้มือถือ{v}", "โทรศัพท์ของผมเป็น{v}"], ["ผมใช้มือถือยี่ห้ออะไร"], "คุณใช้มือถือ{v}ครับ",
             lambda r: r.choice(PHONES)),
        _rel("allergy", ["ผมแพ้{v}นะ ห้ามกินเด็ดขาด", "ผมกิน{v}ไม่ได้ แพ้"], ["ผมแพ้อะไร", "ผมกินอะไรไม่ได้"],
             "คุณแพ้{v}ครับ", lambda r: r.choice(FOODS + V.fruits)),
        _rel("blood", ["ผมกรุ๊ปเลือด{v}"], ["ผมกรุ๊ปเลือดอะไร"], "คุณกรุ๊ปเลือด{v}ครับ", lambda r: r.choice(BLOOD)),
        _rel("birthday", ["ผมเกิดเดือน{v}", "วันเกิดผมอยู่ในเดือน{v}"], ["ผมเกิดเดือนอะไร", "วันเกิดผมเดือนไหน"],
             "คุณเกิดเดือน{v}ครับ", lambda r: r.choice(MONTHS)),
        _rel("lucky", ["เลขนำโชคของผมคือ {v}"], ["เลขนำโชคของผมคืออะไร"], "เลขนำโชคของคุณคือ {v} ครับ",
             lambda r: str(r.randint(1, 999))),
        _rel("room", ["ผมพักห้อง {v}", "ห้องของผมเลขที่ {v}"], ["ผมพักห้องเลขที่เท่าไหร่", "ห้องผมเลขอะไร"],
             "คุณพักห้อง {v} ครับ", lambda r: str(r.randint(100, 2999))),
        _rel("place", ["ร้านประจำของผมชื่อร้าน{v}", "ผมชอบไปนั่งร้าน{v}"], ["ร้านประจำของผมชื่ออะไร"],
             "ร้านประจำของคุณคือร้าน{v}ครับ", V.word),
    ]
    return R


def _fill(t: str, v: str, p: str) -> str:
    return re.sub(r"  +", " ", t.replace("{v}", v).replace("{p}", p))


EN_NAMES = ["Olivia", "Liam", "Emma", "Noah", "Charlotte", "Oliver", "Amelia", "Elijah", "Sophia", "Lucas", "Mia", "Mason",
            "Harper", "Ethan", "Evelyn", "Logan", "Abigail", "Caleb", "Scarlett", "Henry", "Chloe", "Wyatt", "Zoe",
            "Gabriel", "Nora", "Jasper", "Hazel", "Felix", "Ivy", "Rowan", "Margot", "Theo", "Quentin", "Beatrix"]
EN_WORDS = ["Biscuit", "Pickles", "Waffles", "Pepper", "Nugget", "Maple", "Mochi", "Tofu", "Pumpkin", "Cookie", "Peanut",
            "Marble", "Clover", "Domino", "Sprout", "Tinker", "Juniper", "Basil", "Pebble", "Noodle", "Sushi", "Comet"]
EN_FRUITS = ["mango", "durian", "mangosteen", "blueberry", "watermelon", "kiwi", "pineapple", "papaya", "cherry", "lychee"]
EN_SPORTS = ["badminton", "tennis", "rock climbing", "swimming", "basketball", "volleyball", "surfing", "fencing"]
EN_CITIES = ["Lisbon", "Kyoto", "Reykjavik", "Vancouver", "Prague", "Seoul", "Melbourne", "Edinburgh", "Cusco", "Oslo"]
EN_PETS = ["dog", "cat", "rabbit", "parrot", "hamster", "turtle"]
NEVER_TOLD_EN = "You haven't told me that yet."


def relations_en(V: ValuePools):
    n = lambda r: r.choice(EN_NAMES) if r.random() < 0.6 else V.name(r)
    w = lambda r: r.choice(EN_WORDS)
    return [
        _rel("partner", ["My girlfriend's name is {v}.", "I'm dating {v}.", "My partner is called {v}."],
             ["What's my girlfriend's name?", "Who am I dating?", "What is my partner called?"], "Your partner is {v}.", n),
        _rel("mother", ["My mom's name is {v}."], ["What's my mom's name?"], "Your mom's name is {v}.", n),
        _rel("bestfriend", ["My best friend is {v}."], ["Who is my best friend?"], "Your best friend is {v}.", n),
        _rel("boss", ["My manager is called {v}."], ["What's my manager's name?"], "Your manager is {v}.", n),
        _rel("pet", ["My {p} is named {v}.", "I just adopted a {p} and named it {v}."],
             ["What's my {p}'s name?", "What did I name my {p}?"], "Your {p} is named {v}.", w),
        _rel("fruit", ["My favorite fruit is {v}."], ["What's my favorite fruit?"], "Your favorite fruit is {v}.",
             lambda r: r.choice(EN_FRUITS)),
        _rel("sport", ["I play {v} every weekend."], ["What sport do I play?"], "You play {v}.", lambda r: r.choice(EN_SPORTS)),
        _rel("city", ["I was born in {v}.", "My hometown is {v}."], ["Where was I born?", "What's my hometown?"],
             "You were born in {v}.", lambda r: r.choice(EN_CITIES)),
        _rel("trip", ["Next month I'm flying to {v}."], ["Where am I flying next month?"], "You're flying to {v}.",
             lambda r: r.choice(EN_CITIES)),
        _rel("code", ["My locker code is {v}.", "Remember: my door PIN is {v}."], ["What's my locker code?", "What is my door PIN?"],
             "It's {v}.", lambda r: str(r.randint(1000, 999999))),
        _rel("nickname", ["Everyone calls me {v}."], ["What does everyone call me?"], "Everyone calls you {v}.", w),
        _rel("allergy", ["I'm allergic to {v}."], ["What am I allergic to?"], "You're allergic to {v}.",
             lambda r: r.choice(["peanuts", "shrimp", "milk", "eggs", "cats", "pollen", "shellfish"])),
    ]


def personal_episode(V: ValuePools, rng: random.Random, absent_p: float = 0.2, en_p: float = 0.3) -> dict:
    """1-4 personal facts (real words), told in 1-2 sessions, maybe packed / with fillers; asks 1-2 told facts
    (answer must be the value, NOT "never told"), sometimes an untold relation (-> NEVER_TOLD).
    en_p: fraction of episodes in English (user asked for English data too)."""
    en = rng.random() < en_p
    R = relations_en(V) if en else relations(V)
    PETS_ = EN_PETS if en else PETS
    n = rng.randint(1, 4)
    picks = rng.sample(R, n + 1)
    facts = []
    for r in picks[:n]:
        for _ in range(200):   # value-space partition (tiny spaces like blood type cannot be split)
            v = r["val"](rng)
            if in_test_partition(v, 4) == V.test:
                break
        p = rng.choice(PETS_)
        sp = "" if en else (" " if rng.random() < 0.3 else "")
        facts.append({"say": _fill(rng.choice(r["says"]), sp + v, p), "ask": _fill(rng.choice(r["asks"]), v, p),
                      "ans": _fill(r["ans"], v, p), "val": v})
    tails = ["", " Remember that.", " Just so you know."] if en else ["", " นะครับ", " จำไว้ด้วยนะ", "ครับ"]
    msgs = [f["say"] + rng.choice(tails) for f in facts]
    if n > 1 and rng.random() < 0.35:
        msgs = [(" Also, " if en else " และ").join(msgs)]
    if rng.random() < 0.5:
        fill = ["It rained all day today.", "I watched a great movie last night.", "Work has been crazy this week.",
                "I went jogging this morning.", "Traffic was terrible today."] if en else FILLERS
        msgs += rng.sample(fill, rng.randint(1, 2))
    rng.shuffle(msgs)
    if len(msgs) > 2 and rng.random() < 0.4:   # split over two sessions with a gap
        cut = rng.randint(1, len(msgs) - 1)
        sessions = [{"msgs": msgs[:cut], "gap": 0}, {"msgs": msgs[cut:], "gap": rng.choice([0, 1, 3])}]
    else:
        sessions = [{"msgs": msgs, "gap": 0}]
    asked = rng.sample(facts, min(2, n))
    qa = [(f["ask"], f["ans"], f["val"]) for f in asked]
    notes = {f["ask"]: (f'The user told me: "{f["say"]}"' if en else f'ผู้ใช้เคยบอกไว้: "{f["say"]}"') for f in asked}
    if rng.random() < absent_p:
        r = picks[n]
        qa.append((_fill(rng.choice(r["asks"]), "", rng.choice(PETS_)), NEVER_TOLD_EN if en else NEVER_TOLD, None))
    return {"sessions": sessions, "qa": qa, "notes": notes}


if __name__ == "__main__":
    V = ValuePools("train")
    print(len(V.names), len(V.words), V.names[:5], V.words[:5])
    rng = random.Random(0)
    for _ in range(3):
        print(json.dumps(personal_episode(V, rng), ensure_ascii=False))
