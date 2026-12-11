"""v5c data: secretary / agent-style memory ("real-world use") in Thai + English.

What a personal assistant must remember from chat and give back exactly:
  * unique strings: booking refs, parcel tracking numbers, order numbers, Wi-Fi passwords, door codes,
    phone numbers, e-mails, licence plates, invoice numbers, project code names, new contacts' names
  * appointments / deadlines / places (day + time, date, room / parking spot), amounts
and the decisions around writing memory (learned by the neural gates, no hand-written rules):
  * store            "the booking ref for the Chiang Mai flight is 7KQ2XM"
  * disambiguate     two items of the same kind (home Wi-Fi vs mum's Wi-Fi) -> answer the one asked
  * update           "the dentist moved to Thursday 16:00" -> answer the NEW value
  * not yet known    "no tracking number yet, I'll tell you later" -> "you haven't told me"
  * forget           "trip cancelled, delete that booking ref" -> "you haven't told me" (no stale value)
  * distractors      assistant-style requests and small talk, some containing other numbers

Episode format = personal_facts.personal_episode: {"sessions": [{"msgs": [...], "gap": d}], "qa": [(q, a, val|None)]}.
Held-out split: values are random (unique) anyway; the check also uses contexts and one ask template per kind that
training never sees.
"""
from __future__ import annotations

import json
import random
import string

from personal_facts import NEVER_TOLD, NEVER_TOLD_EN, ValuePools, in_test_partition

DAYS = ["วันจันทร์", "วันอังคาร", "วันพุธ", "วันพฤหัส", "วันศุกร์", "วันเสาร์", "วันอาทิตย์", "พรุ่งนี้", "มะรืนนี้"]
DAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "tomorrow"]
MONTHS = ["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม", "กันยายน", "ตุลาคม",
          "พฤศจิกายน", "ธันวาคม"]
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
TH_CONS = "กขคงจฉชซฌญฐฒณดตถทธนบปผพฟภมยรลวศษสหฬอฮ"
EN_FIRST = ["anna", "ben", "chloe", "daniel", "emma", "felix", "grace", "henry", "ivy", "jack", "kate", "liam", "mia",
            "noah", "olivia", "peter", "rachel", "sam", "tina", "victor"]
EN_LAST = ["wong", "smith", "tan", "lee", "garcia", "brown", "kim", "nguyen", "patel", "chen", "silva", "jones"]
DOMAINS = ["siamtek.co.th", "bluewave.io", "nexora.com", "primeco.co.th", "kaewmail.com", "lumina.asia", "orchid.net"]
PW_WORDS = ["mango", "sunflower", "tiger", "coconut", "rainbow", "panda", "lotus", "dragon", "monsoon", "jasmine",
            "phoenix", "durian", "falcon", "maple", "ocean", "lychee"]
CODENAMES_EN = ["Orion", "Bluebird", "Kraken", "Saffron", "Atlas", "Nimbus", "Lantern", "Cobalt", "Juniper", "Halcyon",
                "Quartz", "Monsoon", "Sparrow", "Tamarind", "Zephyr", "Ember"]


def _code(rng, n, alphabet="ABCDEFGHJKLMNPQRSTUVWXYZ23456789"):
    return "".join(rng.choice(alphabet) for _ in range(n))


def _digits(rng, n):
    return "".join(rng.choice(string.digits) for _ in range(n))


def v_booking(rng): return _code(rng, 6)
def v_tracking(rng):
    return rng.choice([lambda: f"{_code(rng, 2, string.ascii_uppercase)}{_digits(rng, 9)}TH",
                       lambda: f"TH{_digits(rng, 10)}", lambda: f"KEX{_digits(rng, 9)}"])()
def v_order(rng): return f"#{_digits(rng, rng.choice([5, 6, 7]))}"
def v_invoice(rng): return f"INV-{rng.choice([2025, 2026])}-{_digits(rng, 4)}"
def v_wifi(rng):
    w = rng.choice(PW_WORDS)
    w = w.capitalize() if rng.random() < 0.5 else w
    return f"{w}{rng.choice(['', '@', '#', '_'])}{rng.randint(1, 9999)}"
def v_pin(rng): return _digits(rng, rng.choice([4, 4, 5, 6]))
def v_phone(rng): return f"0{rng.choice('689')}{_digits(rng, 1)}-{_digits(rng, 3)}-{_digits(rng, 4)}"
def v_email(rng): return f"{rng.choice(EN_FIRST)}.{rng.choice(EN_LAST)}@{rng.choice(DOMAINS)}"
def v_plate(rng): return f"{rng.choice(['', str(rng.randint(1, 9))])}{rng.choice(TH_CONS)}{rng.choice(TH_CONS)} {rng.randint(1, 9999)}"
def v_time(rng): return f"{rng.randint(7, 20)}:{rng.choice(['00', '15', '30', '45'])}"
def v_daytime(rng): return f"{rng.choice(DAYS)} {v_time(rng)}"
def v_daytime_en(rng): return f"{rng.choice(DAYS_EN)} at {v_time(rng)}"
def v_date(rng): return f"{rng.randint(1, 28)} {rng.choice(MONTHS)}"
def v_date_en(rng): return f"{rng.choice(MONTHS_EN)} {rng.randint(1, 28)}"
def v_room(rng, c=""):
    if "จอด" in c:
        return f"ชั้น B{rng.randint(1, 3)} ช่อง {rng.randint(1, 120)}"
    if "ประชุม" in c:
        return f"ห้องประชุม {rng.choice('ABCDE')}{rng.randint(1, 9)}"
    return rng.choice([f"ห้อง {rng.randint(2, 15)}{rng.randint(1, 3):02d}", f"โต๊ะ {rng.randint(1, 40)}"])
def v_room_en(rng, c=""):
    if "parking" in c:
        return f"level B{rng.randint(1, 3)} spot {rng.randint(1, 120)}"
    if "meeting" in c:
        return f"meeting room {rng.choice('ABCDE')}{rng.randint(1, 9)}"
    return f"room {rng.randint(2, 15)}{rng.randint(1, 3):02d}"
def v_amount(rng): return f"{rng.randint(1, 99) * rng.choice([50, 100, 250, 1000]):,} บาท"
def v_amount_en(rng): return f"{rng.randint(1, 99) * rng.choice([5, 10, 25, 100]):,} dollars"


def K(key, ctx_train, ctx_test, val, says, asks, ans, upd, pending, forget):
    """One memory kind. Templates use {c}=context, {v}=value. The LAST ask template is held out for the check."""
    return dict(key=key, ctx_train=ctx_train, ctx_test=ctx_test, val=val, says=says, asks=asks, ans=ans, upd=upd,
                pending=pending, forget=forget)


def kinds_th(V: ValuePools):
    name = V.name
    return [
        K("booking", ["ตั๋วเครื่องบินไปเชียงใหม่", "โรงแรมที่หัวหิน", "ตั๋วรถไฟไปอยุธยา", "ร้านอาหารคืนวันศุกร์", "ตั๋วเครื่องบินไปภูเก็ต",
                      "รีสอร์ตที่เขาใหญ่", "ตั๋วคอนเสิร์ต"],
          ["ตั๋วเครื่องบินไปอุดร", "โฮสเทลที่ปาย", "ตั๋วเรือไปเกาะเต่า"], v_booking,
          ["รหัสจอง{c}คือ {v}", "จด{c}ไว้ให้หน่อย เลขจอง {v}", "{c}จองเรียบร้อยแล้ว รหัส {v}", "จองแล้วนะ {c} โค้ดคือ {v}"],
          ["รหัสจอง{c}คืออะไรนะ", "ขอเลขจอง{c}หน่อย", "{c}ผมจองด้วยรหัสอะไรนะ", "เลขที่การจอง{c}ที่ผมให้จดไว้คืออะไร"],
          "รหัสจอง{c}คือ {v} ครับ",
          ["{c}เปลี่ยนรหัสจองใหม่เป็น {v} แล้วนะ", "แก้นิดนึง เลขจอง{c}ที่ถูกคือ {v}"],
          ["{c}ยังไม่ได้รหัสจองเลย เดี๋ยวได้แล้วจะบอกนะ"], ["ยกเลิก{c}แล้ว ลบรหัสจองนั้นทิ้งได้เลย"]),
        K("tracking", ["พัสดุจากช้อปปี้", "กล่องที่ส่งให้แม่", "เอกสารที่ส่งไปบริษัท", "พัสดุรองเท้าที่สั่ง", "ของที่ส่งไปเชียงราย"],
          ["พัสดุจากลาซาด้า", "ของขวัญที่ส่งให้น้อง"], v_tracking,
          ["เลขพัสดุ{c}คือ {v}", "{c}ส่งแล้วนะ เลขแทร็ก {v}", "จดเลขติดตาม{c}ไว้หน่อย {v}"],
          ["เลขพัสดุ{c}คืออะไร", "ขอเลขแทร็ก{c}หน่อย", "เลขติดตาม{c}ที่ผมบอกไว้คืออะไรนะ"],
          "เลขพัสดุ{c}คือ {v} ครับ",
          ["{c}ส่งใหม่แล้ว เลขพัสดุใหม่คือ {v}"], ["{c}ยังไม่ได้เลขพัสดุเลย"], ["{c}ได้รับแล้ว ลบเลขพัสดุทิ้งได้เลย"]),
        K("order", ["ออเดอร์หูฟัง", "คำสั่งซื้อเสื้อทีม", "ออเดอร์ข้าวกล่องประชุม", "คำสั่งซื้อเก้าอี้ออฟฟิศ"],
          ["ออเดอร์จอมอนิเตอร์", "คำสั่งซื้อหมึกพิมพ์"], v_order,
          ["เลขที่{c}คือ {v}", "{c}ได้เลข {v} นะ", "จดเลข{c}ไว้ด้วย {v}"],
          ["เลขที่{c}คืออะไร", "{c}เลขอะไรนะ", "ขอเลข{c}ที่จดไว้หน่อย"],
          "เลขที่{c}คือ {v} ครับ", ["{c}สั่งใหม่แล้ว เลขใหม่คือ {v}"], ["{c}ยังไม่ได้เลขเลย"], ["ยกเลิก{c}แล้ว ลบเลขทิ้งเลย"]),
        K("invoice", ["ใบแจ้งหนี้ค่าเช่าออฟฟิศ", "ใบแจ้งหนี้ลูกค้าเจ้าใหม่", "ใบเสร็จค่าซ่อมรถ"], ["ใบแจ้งหนี้ค่าโฆษณา"], v_invoice,
          ["เลข{c}คือ {v}", "{c}เลขที่ {v} จดไว้ด้วย"], ["เลข{c}คืออะไรนะ", "{c}เลขที่เท่าไหร่", "ขอเลขที่{c}หน่อย"],
          "เลข{c}คือ {v} ครับ", ["{c}ออกใหม่แล้ว เลขใหม่ {v}"], ["{c}ยังไม่ออกเลย"], ["{c}จ่ายแล้ว ลบทิ้งได้"]),
        K("wifi", ["ไวไฟบ้าน", "ไวไฟออฟฟิศ", "ไวไฟบ้านแม่", "ไวไฟคอนโด", "ไวไฟร้านกาแฟประจำ"], ["ไวไฟห้องประชุม", "ไวไฟบ้านเพื่อน"],
          v_wifi, ["รหัส{c}คือ {v}", "{c}เปลี่ยนรหัสเป็น {v} แล้วนะ จำไว้ด้วย", "พาสเวิร์ด{c} {v}"],
          ["รหัส{c}คืออะไรนะ", "พาสเวิร์ด{c}อะไร", "ขอรหัส{c}หน่อย ลืมไปแล้ว"],
          "รหัส{c}คือ {v} ครับ", ["{c}เพิ่งเปลี่ยนรหัสใหม่ เป็น {v}"], ["{c}ยังไม่ได้ตั้งรหัสเลย"], ["ไม่ใช้{c}แล้ว ลบรหัสทิ้งได้เลย"]),
        K("pin", ["ประตูคอนโด", "ตู้ล็อกเกอร์ที่ฟิตเนส", "ตู้เซฟในออฟฟิศ", "กุญแจรหัสจักรยาน", "ประตูห้องเก็บของ"],
          ["ตู้จดหมายที่บ้าน", "ประตูหลังร้าน"], v_pin,
          ["รหัส{c}คือ {v}", "{c}ใช้รหัส {v} นะ", "จำรหัส{c}ไว้ให้หน่อย {v}"],
          ["รหัส{c}คืออะไร", "{c}กดรหัสอะไรนะ", "รหัสเปิด{c}เท่าไหร่"],
          "รหัส{c}คือ {v} ครับ", ["{c}เปลี่ยนรหัสใหม่เป็น {v} แล้ว"], ["{c}ยังไม่รู้รหัสเลย"], ["ลบรหัส{c}ทิ้งไปเลย ไม่ใช้แล้ว"]),
        K("phone", ["ช่างแอร์", "ช่างประปา", "นิติบุคคลคอนโด", "ร้านซ่อมรถ", "ร้านดอกไม้", "คลินิกทำฟัน"],
          ["ช่างไฟ", "ร้านเค้กแถวบ้าน"], v_phone,
          ["เบอร์{c}คือ {v}", "จดเบอร์{c}ไว้ {v}", "{c}เบอร์ {v} นะ"],
          ["เบอร์{c}เบอร์อะไร", "ขอเบอร์{c}หน่อย", "เบอร์โทร{c}ที่ให้จดไว้คืออะไร"],
          "เบอร์{c}คือ {v} ครับ", ["{c}เปลี่ยนเบอร์ใหม่เป็น {v}"], ["ยังไม่มีเบอร์{c}เลย"], ["ลบเบอร์{c}ทิ้งได้เลย ไม่ใช้แล้ว"]),
        K("email", ["ลูกค้ารายใหม่", "ฝ่ายบัญชีของซัพพลายเออร์", "ผู้จัดงานสัมมนา", "อาจารย์ที่ปรึกษา"], ["เอเจนซีโฆษณา"], v_email,
          ["อีเมล{c}คือ {v}", "{c}ใช้อีเมล {v}", "จดอีเมล{c}ไว้หน่อย {v}"],
          ["อีเมล{c}คืออะไร", "ขออีเมล{c}หน่อย", "ต้องส่งเมลหา{c} ที่อยู่อีเมลอะไรนะ"],
          "อีเมล{c}คือ {v} ครับ", ["{c}เปลี่ยนอีเมลเป็น {v} แล้ว"], ["ยังไม่ได้อีเมล{c}เลย"], ["ลบอีเมล{c}ทิ้งได้เลย"]),
        K("plate", ["รถที่เช่ามา", "รถของพ่อ", "รถตู้ที่จะมารับ", "รถของคุณแม่"], ["รถแท็กซี่ที่ลืมของไว้"], v_plate,
          ["ทะเบียน{c}คือ {v}", "{c}ทะเบียน {v} นะ"], ["ทะเบียน{c}อะไร", "{c}ทะเบียนอะไรนะ", "ป้ายทะเบียน{c}ที่บอกไว้คืออะไร"],
          "ทะเบียน{c}คือ {v} ครับ", ["เปลี่ยนคันแล้ว {c}ทะเบียนใหม่คือ {v}"], ["ยังไม่รู้ทะเบียน{c}เลย"], ["คืน{c}แล้ว ลบทะเบียนทิ้งได้"]),
        K("appt", ["นัดหมอฟัน", "ประชุมกับลูกค้า", "นัดตัดผม", "คอลกับทีมต่างประเทศ", "นัดตรวจสุขภาพ", "สัมภาษณ์งาน"],
          ["นัดซ่อมโน้ตบุ๊ก", "นัดดูคอนโด"], v_daytime,
          ["{c}คือ {v}", "{c} {v} นะ อย่าลืม", "ลงตาราง{c}ให้หน่อย {v}"],
          ["{c}วันไหนกี่โมง", "{c}เมื่อไหร่นะ", "{c}ที่ผมบอกไว้คือวันไหน"],
          "{c}คือ {v} ครับ", ["เลื่อน{c}เป็น {v} แทนนะ", "{c}ย้ายไปเป็น {v}"], ["{c}ยังไม่ได้นัดวันเลย"], ["ยกเลิก{c}แล้ว"]),
        K("deadline", ["ส่งรายงานไตรมาส", "ยื่นภาษี", "จ่ายค่าบัตรเครดิต", "ต่อประกันรถ", "ส่งใบเสนอราคา"], ["ต่อวีซ่า"], v_date,
          ["กำหนด{c}คือวันที่ {v}", "{c}ภายในวันที่ {v} นะ"], ["{c}ต้องทำภายในวันไหน", "เดดไลน์{c}วันที่เท่าไหร่", "{c}ครบกำหนดวันไหนนะ"],
          "{c}ภายในวันที่ {v} ครับ", ["{c}เลื่อนเป็นวันที่ {v} แล้ว"], ["{c}ยังไม่รู้กำหนดเลย"], ["{c}เสร็จแล้ว ลบออกได้"]),
        K("place", ["ห้องประชุมพรุ่งนี้", "ที่จอดรถวันนี้", "ห้องพักที่โรงแรม", "โต๊ะที่จองไว้"], ["ห้องสอบ"], v_room,
          ["{c}คือ {v}", "{c}อยู่ที่ {v} นะ"], ["{c}อยู่ไหนนะ", "{c}คือที่ไหน", "ผมบอกไว้ว่า{c}อยู่ตรงไหน"],
          "{c}อยู่ที่ {v} ครับ", ["{c}ย้ายไป {v} แล้ว"], ["ยังไม่รู้{c}เลย"], ["ไม่ต้องจำ{c}แล้วนะ"]),
        K("amount", ["ค่าเช่าเดือนนี้", "งบโปรเจกต์ใหม่", "ค่ามัดจำห้องจัดเลี้ยง", "ค่าซ่อมแอร์"], ["ค่าคอร์สเรียนภาษา"], v_amount,
          ["{c}คือ {v}", "{c}ทั้งหมด {v}"], ["{c}เท่าไหร่", "{c}กี่บาทนะ", "{c}ที่ผมบอกไว้เป็นเงินเท่าไหร่"],
          "{c}คือ {v} ครับ", ["{c}ปรับเป็น {v} แล้ว"], ["{c}ยังไม่รู้ยอดเลย"], ["ลบเรื่อง{c}ทิ้งได้เลย"]),
        K("contact", ["เจ้าหน้าที่ธนาคารที่ดูแลผม", "หมอที่นัดไว้", "เพื่อนร่วมงานคนใหม่", "ลูกค้าที่เจอเมื่อวาน", "คนส่งของประจำ"],
          ["ช่างที่มาซ่อมหลังคา"], lambda rng: name(rng),
          ["{c}ชื่อ{v}", "{c}ชื่อคุณ{v}นะ", "จำไว้ว่า{c}ชื่อ{v}"], ["{c}ชื่ออะไร", "{c}ชื่ออะไรนะ ลืมแล้ว", "ชื่อของ{c}ที่ผมเล่าไว้คืออะไร"],
          "{c}ชื่อ{v}ครับ", ["ผมจำผิด {c}ชื่อ{v}ต่างหาก"], ["ยังไม่รู้ชื่อ{c}เลย"], ["ไม่ต้องจำชื่อ{c}แล้ว"]),
        K("codename", ["โปรเจกต์ใหม่ของทีม", "แคมเปญปีหน้า", "แอปที่กำลังทำ"], ["ระบบใหม่ของบริษัท"],
          lambda rng: rng.choice([f"โปรเจกต์{V.word(rng)}", rng.choice(CODENAMES_EN)]),
          ["ชื่อ{c}คือ {v}", "{c}ใช้ชื่อว่า {v}"], ["ชื่อ{c}คืออะไร", "{c}ชื่ออะไรนะ", "{c}เราตั้งชื่อว่าอะไร"],
          "ชื่อ{c}คือ {v} ครับ", ["เปลี่ยนชื่อ{c}เป็น {v} แล้ว"], ["{c}ยังไม่ได้ตั้งชื่อเลย"], ["ยกเลิก{c}แล้ว"]),
    ]


def kinds_en():
    return [
        K("booking", ["flight to Tokyo", "hotel in Bali", "train to Kyoto", "dinner on Friday", "car rental in Perth"],
          ["ferry to Koh Tao", "hostel in Seoul"], v_booking,
          ["The booking reference for the {c} is {v}.", "Note this down: {c}, confirmation code {v}.", "Booked the {c}, ref {v}."],
          ["What's the booking ref for the {c}?", "Which confirmation code did I give you for the {c}?",
           "Remind me of the {c} booking number."],
          "The booking reference for the {c} is {v}.", ["The {c} got rebooked, the new ref is {v}."],
          ["I don't have the booking ref for the {c} yet, I'll send it later."], ["The {c} is cancelled, delete that ref."]),
        K("tracking", ["parcel from Amazon", "package I sent to my sister", "documents for the bank"], ["box of books"], v_tracking,
          ["Tracking number for the {c}: {v}.", "The {c} shipped, tracking {v}."],
          ["What's the tracking number for the {c}?", "Give me the {c} tracking code.", "Which tracking number did I save for the {c}?"],
          "The tracking number for the {c} is {v}.", ["The {c} was re-sent, new tracking {v}."],
          ["No tracking number for the {c} yet."], ["The {c} arrived, you can delete the tracking number."]),
        K("wifi", ["home Wi-Fi", "office Wi-Fi", "Wi-Fi at my parents' place", "studio Wi-Fi"], ["guest Wi-Fi"], v_wifi,
          ["The {c} password is {v}.", "Save the {c} password: {v}."],
          ["What's the {c} password?", "I forgot the {c} password, what is it?", "Tell me the {c} password again."],
          "The {c} password is {v}.", ["I changed the {c} password to {v}."], ["The {c} has no password yet."],
          ["We don't use the {c} anymore, forget that password."]),
        K("pin", ["gym locker", "building door", "bike lock", "office safe"], ["mailbox"], v_pin,
          ["The {c} code is {v}.", "Remember the {c} code for me: {v}."], ["What's the {c} code?", "Which code opens the {c}?",
                                                                          "What code did I set for the {c}?"],
          "The {c} code is {v}.", ["New {c} code: {v}."], ["I don't know the {c} code yet."], ["Delete the {c} code, it's gone."]),
        K("phone", ["plumber", "electrician", "dentist's office", "landlord"], ["florist"], v_phone,
          ["The {c}'s number is {v}.", "Save the {c}'s number: {v}."], ["What's the {c}'s number?", "Give me the {c}'s phone number.",
                                                                        "Which number did I save for the {c}?"],
          "The {c}'s number is {v}.", ["The {c} has a new number: {v}."], ["I don't have the {c}'s number yet."],
          ["Delete the {c}'s number."]),
        K("email", ["new client", "conference organiser", "recruiter"], ["accountant"], v_email,
          ["The {c}'s email is {v}.", "Note the {c}'s email: {v}."], ["What's the {c}'s email?", "Which address do I email the {c} at?",
                                                                      "What email did I give you for the {c}?"],
          "The {c}'s email is {v}.", ["The {c} changed email to {v}."], ["I don't have the {c}'s email yet."],
          ["Forget the {c}'s email."]),
        K("appt", ["dentist appointment", "client meeting", "haircut", "team call", "job interview"], ["car service"], v_daytime_en,
          ["My {c} is {v}.", "Put the {c} in my calendar: {v}."], ["When is my {c}?", "What time is the {c}?",
                                                                  "When did I say the {c} was?"],
          "Your {c} is {v}.", ["The {c} moved to {v}."], ["The {c} isn't scheduled yet."], ["The {c} is cancelled."]),
        K("deadline", ["tax filing", "quarterly report", "visa renewal"], ["insurance renewal"], v_date_en,
          ["The {c} is due {v}.", "Deadline for the {c}: {v}."], ["When is the {c} due?", "What's the deadline for the {c}?",
                                                                 "When did I say the {c} was due?"],
          "The {c} is due {v}.", ["The {c} deadline moved to {v}."], ["No deadline for the {c} yet."], ["The {c} is done, drop it."]),
        K("place", ["parking spot today", "hotel room", "meeting tomorrow"], ["exam hall"], v_room_en,
          ["My {c} is {v}.", "The {c} is in {v}."], ["Where is my {c}?", "What's my {c}?", "Where did I say the {c} was?"],
          "Your {c} is {v}.", ["The {c} changed to {v}."], ["I don't know the {c} yet."], ["Forget the {c}."]),
        K("codename", ["new team project", "next campaign"], ["secret side project"], lambda rng: f"Project {rng.choice(CODENAMES_EN)}",
          ["The {c} is called {v}.", "We named the {c} {v}."], ["What's the {c} called?", "What did we name the {c}?",
                                                              "What's the name of the {c}?"],
          "The {c} is called {v}.", ["We renamed the {c} to {v}."], ["The {c} has no name yet."], ["The {c} is cancelled."]),
    ]


ASSIST_FILLERS = ["ช่วยร่างอีเมลขอลางานวันศุกร์ให้หน่อย", "สรุปข่าวเช้านี้ให้ฟังหน่อย", "พรุ่งนี้ฝนจะตกไหมนะ", "วันนี้ประชุมยาวเหนื่อยมาก",
                  "แปลคำว่า deadline เป็นไทยให้หน่อย", "เมื่อเช้ากาแฟแก้วละ 65 บาท แพงขึ้นอีกแล้ว", "ช่วยคิดแคปชันขายของให้หน่อย",
                  "รถติดมากเลยวันนี้ ใช้เวลาเกือบชั่วโมง", "ขอสูตรผัดกะเพราง่ายๆ หน่อย", "วันนี้ห้องประชุมแอร์หนาวมาก",
                  "หัวหน้าบอกว่าเดือนนี้งานเยอะ", "ช่วยเตือนให้ดื่มน้ำบ่อยๆ ด้วยนะ", "เมื่อวานนอนตีสองเลย"]
ASSIST_FILLERS_EN = ["Can you draft a polite email declining the invite?", "Summarise today's news for me.",
                     "Will it rain tomorrow?", "That meeting was exhausting.", "Coffee was 4 dollars this morning, crazy.",
                     "Give me a quick pasta recipe.", "Traffic took me an hour today.", "Translate 'thank you' into Japanese.",
                     "My boss says this month will be busy."]


_TPL = None


def _augment(kinds: list, lang: str, split: str) -> list:
    """Merge Gemma-4 phrasings (dataset/assistant_templates.json): train <- gemma-4-26b, check <- gemma-4-31b."""
    global _TPL
    if _TPL is None:
        from pathlib import Path
        f = Path(__file__).resolve().parent / "dataset" / "assistant_templates.json"
        _TPL = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    out = []
    for k in kinds:   # build BOTH splits, then make the check strictly disjoint from training
        gtr = _TPL.get(f"train/{lang}/{k['key']}", {})
        gte = _TPL.get(f"test/{lang}/{k['key']}", {})
        tr = dict(k)
        for f in ("says", "upd", "pending", "forget"):
            tr[f] = k[f] + gtr.get(f, [])
        tr["asks"] = k["asks"][:-1] + gtr.get("asks", [])          # last hand-written ask is held out
        tr["ctx_train"] = [c for c in k["ctx_train"] + gtr.get("contexts", []) if c not in k["ctx_test"]]
        if split == "train":
            out.append(tr)
            continue
        te = dict(k)
        for f in ("says", "upd", "pending", "forget", "asks"):
            pool = (gte.get(f, []) + (k["asks"][-1:] if f == "asks" else []))
            pool = [t for t in dict.fromkeys(pool) if t not in tr[f]]
            te[f] = pool or k[f][:1]                                   # fallback only if Gemma-31B gave nothing
        seen = set(tr["ctx_train"])
        te["ctx_test"] = [c for c in dict.fromkeys(k["ctx_test"] + gte.get("contexts", [])) if c not in seen]
        te["ctx_train"] = []
        out.append(te)
    return out


def assistant_episode(V: ValuePools, rng: random.Random, split: str = "train", en_p: float = 0.3,
                      ops: dict | None = None) -> dict:
    """2-4 items told over 1-3 sessions with assistant-style distractors; then 1-3 questions.
    ops: probabilities of item fates (store / update / pending / forget)."""
    ops = ops or {"store": 0.55, "update": 0.2, "pending": 0.13, "forget": 0.12}
    en = rng.random() < en_p
    test = split != "train"
    kinds = _augment(kinds_en() if en else kinds_th(V), "en" if en else "th", split)
    never = NEVER_TOLD_EN if en else NEVER_TOLD
    ctx_of = (lambda k: k["ctx_test"]) if test else (lambda k: k["ctx_train"])
    asks_of = lambda k: k["asks"]

    # choose items; with p=0.35 two items of the SAME kind (different contexts) -> must disambiguate
    n = rng.randint(2, 4)
    items, used = [], set()
    if rng.random() < 0.35:
        k = rng.choice([k for k in kinds if len(ctx_of(k)) >= 2])
        for c in rng.sample(ctx_of(k), 2):
            items.append((k, c))
            used.add((k["key"], c))
    usable = [k for k in kinds if ctx_of(k)]
    while len(items) < n:
        k = rng.choice(usable)
        c = rng.choice(ctx_of(k))
        if (k["key"], c) not in used:
            items.append((k, c))
            used.add((k["key"], c))

    # notes = recall note written inside <think> before answering (v5c_think): quote what the user said
    first, later, qa, notes = [], [], [], {}
    fates = list(ops)
    for k, c in items:
        fate = rng.choices(fates, weights=[ops[f] for f in fates])[0]
        raw = (lambda r, c=c, f=k["val"]: f(r, c)) if k["key"] == "place" else k["val"]

        def val(r, raw=raw):   # value-space partition: train never sees a check value
            for _ in range(200):
                x = raw(r)
                if in_test_partition(x) == test:
                    return x
            return x
        v = val(rng)
        say = lambda t, v=v, c=c: t.replace("{c}", c).replace("{v}", v)
        ask = say(rng.choice(asks_of(k)))
        if fate == "pending":
            m = say(rng.choice(k["pending"]))
            first.append(m)
            qa.append((ask, never, None))
            notes[ask] = f'The user said it is not known yet: "{m}"' if en else f'ผู้ใช้บอกว่ายังไม่มีข้อมูลนี้: "{m}"'
            continue
        m = say(rng.choice(k["says"]))
        first.append(m)
        if fate == "store":
            qa.append((ask, say(k["ans"]), v))
            notes[ask] = f'The user told me: "{m}"' if en else f'ผู้ใช้เคยบอกไว้: "{m}"'
        elif fate == "update":
            v2 = val(rng)
            while v2 == v:
                v2 = val(rng)
            m2 = say(rng.choice(k["upd"]), v=v2)
            later.append(m2)
            qa.append((ask, say(k["ans"], v=v2), v2))
            notes[ask] = (f'The user first said "{m}", then changed it: "{m2}" -> latest is {v2}' if en
                          else f'ผู้ใช้เคยบอก "{m}" แล้วแก้เป็น "{m2}" -> ค่าล่าสุดคือ {v2}')
        else:   # forget
            m2 = say(rng.choice(k["forget"]))
            later.append(m2)
            qa.append((ask, never, None))
            notes[ask] = f'The user asked me to delete it: "{m2}"' if en else f'ผู้ใช้สั่งให้ลบข้อมูลนี้แล้ว: "{m2}"'

    fill = ASSIST_FILLERS_EN if en else ASSIST_FILLERS
    rng.shuffle(first)
    msgs1 = first + rng.sample(fill, rng.randint(0, 2))
    rng.shuffle(msgs1)
    sessions = [{"msgs": msgs1, "gap": 0}]
    if later:   # updates / deletions come AFTER the original value, often in a later session
        msgs2 = later + rng.sample(fill, rng.randint(0, 1))
        rng.shuffle(msgs2)
        if rng.random() < 0.6:
            sessions.append({"msgs": msgs2, "gap": rng.choice([0, 1, 2, 5])})
        else:
            sessions[0]["msgs"] += msgs2
    elif len(msgs1) > 2 and rng.random() < 0.3:
        cut = rng.randint(1, len(msgs1) - 1)
        sessions = [{"msgs": msgs1[:cut], "gap": 0}, {"msgs": msgs1[cut:], "gap": rng.choice([0, 1, 3])}]

    # questions: answerable ones first (heldout_check scores the first answerable), max 3
    rng.shuffle(qa)
    qa.sort(key=lambda t: t[2] is None)
    return {"sessions": sessions, "qa": qa[:3], "notes": notes}


if __name__ == "__main__":
    import sys
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    V = ValuePools(split)
    rng = random.Random(0)
    for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 4):
        print(json.dumps(assistant_episode(V, rng, split), ensure_ascii=False, indent=1))
