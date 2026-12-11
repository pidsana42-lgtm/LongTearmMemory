"""LongMem-TH/EN: a multi-session personal-memory TEST set (Kaggle generator).
Skeleton is programmatic and verifiable (slots, values, sessions, updates, questions); an open LLM (Qwen3-4B-Instruct,
a different model family/version from the training-data generator) only rewrites each fact into a natural chat message
and writes filler chit-chat. Every fact message is checked to contain its exact value string, else a template is used.
Per user: S sessions (8/16/32/64), each 3-7 messages; 20-26 told slots spread over sessions; ~25% of updatable slots
change later (question gold = latest value, stale = old value); 6 never-told slots.
Questions: told (with told-session index -> age), updated, never.  Output: /kaggle/working/longmem_test.jsonl"""
import json, os, random, re, sys, time, subprocess

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
N_USERS = {"th": int(os.environ.get("N_TH", 60)), "en": int(os.environ.get("N_EN", 40))}
S_CHOICES = [8, 16, 32, 64]
MODEL = os.environ.get("GEN_MODEL", "Qwen/Qwen3-4B-Instruct-2507")

# ---------------------------------------------------------------- slots: (key, q_th, fact_th, q_en, fact_en, pool_th, pool_en, updatable, upd_th, upd_en)
S = []
def slot(key, q_th, f_th, q_en, f_en, p_th, p_en, upd=False, u_th=None, u_en=None):
    S.append(dict(key=key, q_th=q_th, f_th=f_th, q_en=q_en, f_en=f_en, p_th=p_th, p_en=p_en, upd=upd,
                  u_th=u_th or f_th, u_en=u_en or f_en))
TH_NAMES = ["มะม่วง", "ข้าวตู", "โมจิ", "ถั่วแดง", "ส้มโอ", "บัวลอย", "ขนุน", "ทองหยอด", "ลูกชิ้น", "ซูชิ", "ปุยฝ้าย", "เต้าหู้", "กะทิ", "ไข่ตุ๋น", "ช็อกโก้", "น้ำแข็ง", "พริกไทย", "ข้าวปั้น"]
EN_PET = ["Biscuit", "Mochi", "Pepper", "Luna", "Milo", "Ziggy", "Nugget", "Hazel", "Otis", "Clover", "Pickles", "Juniper", "Waffles", "Basil", "Tofu", "Maple"]
TH_PEOPLE = ["สมชาย", "วิภา", "อรุณี", "ธนพล", "กมลวรรณ", "ปิยะ", "ณัฐวุฒิ", "สุนิสา", "เอกชัย", "พิมพ์ชนก", "ศุภชัย", "จันทร์เพ็ญ", "ภาณุ", "รัตนา", "วรวุฒิ", "ดารุณี"]
EN_PEOPLE = ["Laura", "Marcus", "Priya", "Tomás", "Hannah", "Kenji", "Olivia", "Rafael", "Sofia", "Daniel", "Amara", "Felix", "Ingrid", "Noah", "Yuki", "Grace"]
TH_CITIES = ["เชียงใหม่", "ขอนแก่น", "ภูเก็ต", "หาดใหญ่", "นครราชสีมา", "อุดรธานี", "พิษณุโลก", "ระยอง", "อุบลราชธานี", "สุราษฎร์ธานี", "ลำปาง", "นครปฐม"]
EN_CITIES = ["Lisbon", "Denver", "Osaka", "Melbourne", "Toronto", "Edinburgh", "Austin", "Prague", "Seattle", "Auckland", "Munich", "Montreal"]
TH_COMP = ["บริษัทสยามดิจิทัล", "ธนาคารกรุงศรี", "โรงพยาบาลรามา", "บริษัทปูนซิเมนต์ไทย", "การบินไทย", "บริษัทแสนสิริ", "ทรูคอร์ปอเรชั่น", "บริษัทเซ็นทรัล", "โรงเรียนสาธิต", "บริษัทไลน์แมน"]
EN_COMP = ["Nordwind Labs", "Bluefin Analytics", "Harbor Health", "Copperleaf Studio", "Atlas Freight", "Brightpath Schools", "Vela Robotics", "Juniper Bank", "Orchid Media", "Summit Outdoor"]
slot("dog", "หมาของผมชื่ออะไร", "ผมเลี้ยงหมาชื่อ{v}", "What's my dog's name?", "I have a dog called {v}", TH_NAMES, EN_PET)
slot("cat", "แมวของผมชื่ออะไร", "แมวที่บ้านผมชื่อ{v}", "What's my cat's name?", "my cat is named {v}", TH_NAMES, EN_PET)
slot("city", "ตอนนี้ผมอาศัยอยู่จังหวัดอะไร", "ตอนนี้ผมอยู่ที่{v}", "Which city do I live in now?", "I live in {v}", TH_CITIES, EN_CITIES, True,
     "ผมย้ายไปอยู่{v}แล้วนะ", "I just moved to {v}")
slot("company", "ผมทำงานที่ไหน", "ผมทำงานอยู่ที่{v}", "Where do I work?", "I work at {v}", TH_COMP, EN_COMP, True,
     "ผมเปลี่ยนงานแล้ว ตอนนี้อยู่ที่{v}", "I changed jobs, I'm now at {v}")
slot("sister", "พี่สาวของผมชื่ออะไร", "พี่สาวผมชื่อ{v}", "What's my sister's name?", "my sister's name is {v}", TH_PEOPLE, EN_PEOPLE)
slot("brother", "น้องชายของผมชื่ออะไร", "น้องชายผมชื่อ{v}", "What's my brother's name?", "my brother is called {v}", TH_PEOPLE, EN_PEOPLE)
slot("friend", "เพื่อนสนิทของผมชื่ออะไร", "เพื่อนสนิทผมชื่อ{v}", "What's my best friend's name?", "my best friend is {v}", TH_PEOPLE, EN_PEOPLE)
slot("boss", "หัวหน้าของผมชื่ออะไร", "หัวหน้าผมชื่อ{v}", "What's my boss's name?", "my boss is {v}", TH_PEOPLE, EN_PEOPLE, True,
     "ตอนนี้ได้หัวหน้าใหม่ชื่อ{v}", "I have a new boss now, {v}")
slot("food", "อาหารที่ผมชอบที่สุดคืออะไร", "อาหารที่ผมชอบที่สุดคือ{v}", "What's my favourite food?", "my favourite food is {v}",
     ["ข้าวซอย", "ส้มตำปู", "แกงเขียวหวาน", "ผัดกะเพราหมูกรอบ", "ต้มยำกุ้ง", "ขนมจีนน้ำยา", "ข้าวมันไก่", "หมูกระทะ", "ก๋วยเตี๋ยวเรือ", "ราดหน้า"],
     ["ramen", "paella", "lasagna", "pho", "tacos al pastor", "butter chicken", "falafel", "bibimbap", "goulash", "risotto"])
slot("allergy", "ผมแพ้อาหารอะไร", "ผมแพ้{v}", "What food am I allergic to?", "I'm allergic to {v}",
     ["กุ้ง", "ถั่วลิสง", "นมวัว", "ปู", "ไข่", "งา", "หอยนางรม", "แป้งสาลี"], ["shrimp", "peanuts", "milk", "crab", "eggs", "sesame", "oysters", "wheat"])
slot("car", "ผมขับรถยี่ห้ออะไร", "ผมขับรถ{v}", "What car do I drive?", "I drive a {v}",
     ["โตโยต้า ยาริส", "ฮอนด้า ซิตี้", "มาสด้า 2", "อีซูซุ ดีแมคซ์", "บีวายดี ดอลฟิน", "นิสสัน อัลเมร่า", "ซูซูกิ สวิฟท์", "เอ็มจี 4"],
     ["Subaru Outback", "Honda Civic", "Mazda 3", "Ford Ranger", "Tesla Model 3", "Kia Niro", "VW Golf", "Volvo XC40"], True,
     "ผมเพิ่งเปลี่ยนรถเป็น{v}", "I just switched to a {v}")
slot("phone", "ผมใช้มือถือรุ่นอะไร", "ผมใช้มือถือ{v}", "What phone do I use?", "my phone is a {v}",
     ["ไอโฟน 15", "ซัมซุง กาแลคซี่ S24", "ออปโป้ รีโน่ 11", "เสี่ยวหมี่ 14", "วีโว่ V30", "พิกเซล 8"],
     ["iPhone 15", "Galaxy S24", "Pixel 8", "OnePlus 12", "Xperia 1", "Nothing Phone 2"], True,
     "ผมเปลี่ยนมือถือเป็น{v}แล้ว", "I upgraded my phone to a {v}")
slot("birthday", "ผมเกิดเดือนอะไร", "ผมเกิดเดือน{v}", "Which month is my birthday?", "my birthday is in {v}",
     ["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม"],
     ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"])
slot("uni", "ผมเรียนจบจากมหาวิทยาลัยอะไร", "ผมจบจาก{v}", "Which university did I graduate from?", "I graduated from {v}",
     ["มหาวิทยาลัยเชียงใหม่", "จุฬาลงกรณ์มหาวิทยาลัย", "มหาวิทยาลัยขอนแก่น", "มหาวิทยาลัยเทคโนโลยีสุรนารี", "มหาวิทยาลัยสงขลานครินทร์", "มหาวิทยาลัยมหิดล", "มหาวิทยาลัยธรรมศาสตร์"],
     ["University of Leeds", "McGill University", "Kyoto University", "Monash University", "TU Delft", "UC Davis", "University of Otago"])
slot("hobby", "งานอดิเรกของผมคืออะไร", "งานอดิเรกของผมคือ{v}", "What's my hobby?", "my hobby is {v}",
     ["ถ่ายภาพฟิล์ม", "ปลูกแคคตัส", "ปั่นจักรยาน", "เล่นกีตาร์", "ทำขนมปัง", "ตกปลา", "วาดสีน้ำ", "ปีนผา"],
     ["film photography", "growing cacti", "cycling", "playing the cello", "baking sourdough", "fly fishing", "watercolor painting", "bouldering"])
slot("team", "ผมเชียร์ทีมฟุตบอลอะไร", "ผมเชียร์{v}", "Which football team do I support?", "I support {v}",
     ["ลิเวอร์พูล", "แมนยู", "อาร์เซนอล", "เชลซี", "บุรีรัมย์ ยูไนเต็ด", "บาร์เซโลน่า", "เรอัล มาดริด", "บาเยิร์น"],
     ["Liverpool", "Arsenal", "Celtic", "Ajax", "Napoli", "Benfica", "Dortmund", "Boca Juniors"])
slot("coffee", "ผมชอบกาแฟแบบไหน", "ผมชอบสั่ง{v}", "How do I take my coffee?", "I always order a {v}",
     ["อเมริกาโน่เย็นไม่หวาน", "ลาเต้ร้อน", "คาปูชิโน่", "เอสเพรสโซ่เย็น", "มอคค่าปั่น", "กาแฟโบราณ"],
     ["flat white", "oat latte", "double espresso", "iced americano", "cortado", "cold brew"], True,
     "ช่วงนี้ผมเปลี่ยนมากิน{v}แทน", "lately I've switched to a {v}")
slot("child", "ลูกของผมชื่ออะไร", "ลูกผมชื่อ{v}", "What's my kid's name?", "my kid's name is {v}", TH_NAMES, EN_PEOPLE)
slot("gym", "ผมไปฟิตเนสวันไหน", "ผมไปฟิตเนสทุกวัน{v}", "Which day do I go to the gym?", "I hit the gym every {v}",
     ["จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์"],
     ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], True,
     "ผมย้ายวันไปฟิตเนสเป็นวัน{v}แล้ว", "I moved my gym day to {v}")
slot("plant", "ต้นไม้ที่ผมเลี้ยงชื่อพันธุ์อะไร", "ผมเลี้ยงต้น{v}ไว้ที่ระเบียง", "What plant do I keep on my balcony?", "I keep a {v} on my balcony",
     ["มอนสเตอร่า", "ลิ้นมังกร", "ยางอินเดีย", "กุหลาบหิน", "โกสน", "เฟิร์นข้าหลวง"], ["monstera", "fiddle-leaf fig", "snake plant", "bonsai juniper", "peace lily", "olive tree"])
slot("movie", "หนังเรื่องโปรดของผมคือเรื่องอะไร", "หนังเรื่องโปรดของผมคือ{v}", "What's my favourite movie?", "my favourite movie is {v}",
     ["ฉลาดเกมส์โกง", "พี่มาก..พระโขนง", "แฟนฉัน", "หลานม่า", "สุริโยไท", "ร่างทรง"],
     ["Spirited Away", "Arrival", "Paddington 2", "The Matrix", "Amélie", "Whiplash"])
slot("blood", "ผมกรุ๊ปเลือดอะไร", "ผมกรุ๊ปเลือด{v}", "What's my blood type?", "my blood type is {v}", ["เอ", "บี", "โอ", "เอบี"], ["A positive", "B negative", "O positive", "AB positive"])
slot("lucky", "เลขนำโชคของผมคือเลขอะไร", "เลขนำโชคของผมคือ{v}", "What's my lucky number?", "my lucky number is {v}", ["7", "9", "13", "24", "38", "56", "81"], ["7", "11", "17", "23", "42", "64", "88"])
slot("savings", "ผมตั้งเป้าเก็บเงินไว้เท่าไหร่", "ผมตั้งเป้าเก็บเงิน{v}บาท", "How much am I trying to save?", "I'm trying to save {v} dollars",
     ["50,000", "120,000", "300,000", "750,000", "1,000,000"], ["5,000", "12,000", "30,000", "75,000", "100,000"], True,
     "ผมปรับเป้าเก็บเงินเป็น{v}บาทแล้ว", "I raised my savings goal to {v} dollars")
slot("bank", "ผมใช้ธนาคารอะไร", "ผมใช้บัญชีธนาคาร{v}", "Which bank do I use?", "I bank with {v}",
     ["กสิกรไทย", "ไทยพาณิชย์", "กรุงเทพ", "กรุงไทย", "ทหารไทยธนชาต", "ออมสิน"], ["Monzo", "Chase", "ING", "Revolut", "Barclays", "Ally"])
slot("instrument", "ผมเล่นเครื่องดนตรีอะไร", "ผมเล่น{v}เป็น", "What instrument do I play?", "I play the {v}",
     ["ซออู้", "ขลุ่ย", "เปียโน", "ไวโอลิน", "ระนาดเอก", "ยูคูเลเล่"], ["oboe", "trumpet", "piano", "banjo", "harp", "drums"])
slot("travel", "ผมกำลังวางแผนเที่ยวประเทศอะไร", "ผมวางแผนจะไปเที่ยว{v}", "Which country am I planning to visit?", "I'm planning a trip to {v}",
     ["ญี่ปุ่น", "เกาหลีใต้", "เวียดนาม", "ไต้หวัน", "สวิตเซอร์แลนด์", "นิวซีแลนด์", "ไอซ์แลนด์"], ["Japan", "Peru", "Morocco", "Norway", "Vietnam", "Chile", "Greece"], True,
     "แผนเปลี่ยนแล้ว จะไปเที่ยว{v}แทน", "plans changed, I'm going to {v} instead")
slot("color", "สีที่ผมชอบที่สุดคือสีอะไร", "สีที่ผมชอบที่สุดคือสี{v}", "What's my favourite colour?", "my favourite colour is {v}",
     ["เขียวมะกอก", "น้ำเงินเข้ม", "ส้มอิฐ", "ม่วงลาเวนเดอร์", "เหลืองมัสตาร์ด", "ชมพูพาสเทล"], ["teal", "burgundy", "mustard yellow", "navy", "lavender", "olive green"])
slot("book", "หนังสือเล่มโปรดของผมคือเล่มอะไร", "หนังสือเล่มโปรดของผมคือ{v}", "What's my favourite book?", "my favourite book is {v}",
     ["เจ้าชายน้อย", "ข้างหลังภาพ", "สี่แผ่นดิน", "คำพิพากษา", "ความสุขของกะทิ"], ["Dune", "Middlemarch", "The Hobbit", "Beloved", "Pachinko"])
slot("neighbor", "เพื่อนบ้านของผมชื่ออะไร", "เพื่อนบ้านผมชื่อ{v}", "What's my neighbour's name?", "my neighbour is {v}", TH_PEOPLE, EN_PEOPLE, True,
     "เพื่อนบ้านใหม่ของผมชื่อ{v}", "my new neighbour is {v}")
FILLER_TOPICS = ["weather", "a news headline", "cooking tips", "a TV series", "traffic", "a math question", "a gift idea", "exercise advice",
                 "a translation request", "how to fix a slow laptop", "sleep tips", "a joke", "a history question", "budget tips", "a science fact",
                 "learning a language", "weekend plans", "a song recommendation", "tea vs coffee", "productivity tips"]

def tmpl_fact(sl, lang, v, update=False):
    return (sl["u_" + lang] if update else sl["f_" + lang]).format(v=v)


def skeleton(lang, uid, rng):
    n_s = S_CHOICES[uid % len(S_CHOICES)]
    slots = S[:]; rng.shuffle(slots)
    n_told = rng.randint(20, min(26, len(slots) - 6))
    told, never = slots[:n_told], slots[n_told:n_told + 6]
    used_vals, facts = set(), []
    for sl in told:
        pool = [x for x in sl["p_" + lang] if x not in used_vals]
        v = rng.choice(pool); used_vals.add(v)
        facts.append({"slot": sl["key"], "value": v, "session": rng.randrange(0, max(1, int(n_s * 0.8)))})
    upd = []
    for f in facts:
        sl = next(s for s in S if s["key"] == f["slot"])
        if sl["upd"] and rng.random() < 0.35 and f["session"] < n_s - 1:
            pool = [x for x in sl["p_" + lang] if x not in used_vals]
            if pool:
                nv = rng.choice(pool); used_vals.add(nv)
                upd.append({"slot": f["slot"], "old": f["value"], "value": nv, "session": rng.randrange(f["session"] + 1, n_s)})
    sessions = [{"gap": 0 if i == 0 else rng.choice([0, 1, 1, 2, 3, 7]), "items": []} for i in range(n_s)]
    for f in facts:
        sessions[f["session"]]["items"].append(("fact", f["slot"], f["value"], False))
    for u in upd:
        sessions[u["session"]]["items"].append(("fact", u["slot"], u["value"], True))
    for s in sessions:
        n_fill = max(0, rng.randint(3, 7) - len(s["items"]))
        s["items"] += [("filler", rng.choice(FILLER_TOPICS), None, False) for _ in range(n_fill)]
        rng.shuffle(s["items"])
    latest = {f["slot"]: (f["value"], f["session"], None) for f in facts}
    for u in sorted(upd, key=lambda u: u["session"]):
        latest[u["slot"]] = (u["value"], u["session"], u["old"])
    qs = []
    for f in facts:
        sl = next(s for s in S if s["key"] == f["slot"])
        v, sess, old = latest[f["slot"]]
        qs.append({"q": sl["q_" + lang], "value": v, "type": "updated" if old else "told", "slot": f["slot"],
                   "told_session": f["session"], "last_session": sess, "stale": old, "age_sessions": n_s - 1 - sess})
    for sl in never:
        qs.append({"q": sl["q_" + lang], "value": None, "type": "never", "slot": sl["key"]})
    return {"user_id": f"{lang}{uid:03d}", "lang": lang, "n_sessions": n_s, "sessions": sessions, "questions": qs}


def main():
    rng = random.Random(20261205)
    users = [skeleton(lang, i, rng) for lang in ("th", "en") for i in range(N_USERS[lang])]
    # ---------------- collect LLM jobs
    jobs = []
    for u in users:
        for si, s in enumerate(u["sessions"]):
            for ii, it in enumerate(s["items"]):
                jobs.append((u["user_id"], si, ii, u["lang"], it))
    print("users", len(users), "messages", len(jobs), flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda:0").eval()

    def prompt(lang, it):
        L = "Thai (casual, natural Thai a real Thai user would type; male speaker using ผม/ครับ)" if lang == "th" else "English (casual)"
        if it[0] == "fact":
            sl = next(s for s in S if s["key"] == it[1])
            base = tmpl_fact(sl, lang, it[2], it[3])
            return (f"Rewrite this as ONE short chat message (1-2 sentences) that a user sends to their AI assistant, in {L}. "
                    f"Add a small natural detail or feeling, but keep the meaning. The message MUST contain the exact text \"{it[2]}\" unchanged. "
                    f"Do not ask a question about it. Output only the message.\nFact: {base}")
        return (f"Write ONE short chat message (1-2 sentences) that a user sends to their AI assistant about {it[1]}, in {L}. "
                f"Do not mention any personal facts (no names, pets, family, job, city). Output only the message.")

    outs = {}
    B = int(os.environ.get("GEN_BS", 48)); t0 = time.time()
    for b in range(0, len(jobs), B):
        chunk = jobs[b:b + B]
        texts = [tok.apply_chat_template([{"role": "user", "content": prompt(j[3], j[4])}], tokenize=False, add_generation_prompt=True) for j in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=80, do_sample=True, temperature=0.8, top_p=0.95, pad_token_id=tok.pad_token_id)
        for j, seq in zip(chunk, o[:, enc.input_ids.shape[1]:]):
            outs[j[:3]] = tok.decode(seq, skip_special_tokens=True).strip().strip('"').split("\n")[0].strip()
        if (b // B) % 20 == 0:
            print(f"gen {b + len(chunk)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    # ---------------- assemble + verify
    n_fallback = n_fact = 0
    with open(f"{OUT}/longmem_test.jsonl", "w") as fo:
        for u in users:
            sess_out = []
            for si, s in enumerate(u["sessions"]):
                msgs = []
                for ii, it in enumerate(s["items"]):
                    txt = outs.get((u["user_id"], si, ii), "")
                    if it[0] == "fact":
                        n_fact += 1
                        if it[2] not in txt or len(txt) > 300:
                            sl = next(x for x in S if x["key"] == it[1]); txt = tmpl_fact(sl, u["lang"], it[2], it[3]); n_fallback += 1
                    elif not txt:
                        continue
                    msgs.append(txt)
                sess_out.append({"gap": s["gap"], "msgs": msgs})
            rec = {"user_id": u["user_id"], "lang": u["lang"], "n_sessions": u["n_sessions"], "sessions": sess_out,
                   "questions": u["questions"], "gen_model": MODEL}
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    st = {"users": len(users), "messages": len(jobs), "fact_msgs": n_fact, "fallback_template": n_fallback, "sec": round(time.time() - t0)}
    json.dump(st, open(f"{OUT}/longmem_stats.json", "w"), indent=1)
    print("DONE", st, flush=True)


if __name__ == "__main__":
    if os.environ.get("DRY") == "1":
        rng = random.Random(1); u = skeleton("th", 3, rng)
        print(json.dumps({k: v for k, v in u.items() if k != "sessions"}, ensure_ascii=False)[:1500])
        print(sum(len(s["items"]) for s in u["sessions"]), "items in", u["n_sessions"], "sessions")
    else:
        main()
