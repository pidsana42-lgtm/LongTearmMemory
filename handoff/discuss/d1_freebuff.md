# d1 — Freebuff (independent review, 2026-12-04)

ไม่ได้แก้โค้ด ไม่ได้เปิดไฟล์ token/credential ใด ๆ อ่านเฉพาะ p2, MORNING_REPORT 20:14→21:45, train_v4.py, Model/nested_memory.py, Model/qwen_memory.py

## 1. ความเสี่ยง/บั๊กที่ใหญ่สุด (ที่ผมไม่เห็นใน p2 §4 หรือ f3)

**ไม่มีใครตรวจว่า "ฝาแฝด" ไม่มี fact นั้นจริง ๆ** `twin_state` (train_v4.py:1151-1170) ตัดข้อความด้วย `vl not in m.lower()` — string match ตรงตัวเท่านั้น ถ้าค่าโผล่ในข้อความอื่นแบบ paraphrase ("ลูกสาวของผม" vs "ลูกสาวชื่อ…"), คนละรูปคำ, หรือค่าซ้ำกับ fact อื่น ข้อความนั้นยังถูกเขียนกลับเข้า memory ⇒ state ฝาแฝด *ยัง decode ค่าได้* แต่ label บอก "ไม่เคยบอก". ผลคือ abstain head เรียนกฎผิด ("ปฏิเสธเพราะเจอค่านี้/เพราะ frame นี้") และ arm นั้นจะ**ดูดีมากบนทุก metric ของ P3** เพราะคู่แฝดยังแยกได้ด้วยอย่างอื่น — ผ่านประตูโดยแก้ผิดจุด. ต้องมี gate ราคาถูกก่อนนับ item: value lens บน state ฝาแฝด ≤ ตัวควบคุม memory ว่าง (~.17–.22 ตาม MORNING 21:45) ไม่งั้นทิ้ง item + log จำนวนที่ทิ้ง.

บั๊กเล็กแต่เงียบ: `vk = frame_k(...)` คืน 0 ได้ → `vslot = a0 - 1` (train_v4.py:570) = ตำแหน่งท้าย prompt ⇒ กลับไปตัดสินที่ token แรกแบบไม่ตั้งใจ ต้อง guard `vk > 0`. และ `twin_never_item` ส่ง `never=PF_LOSS` (:1178) — ปิด PF_LOSS เพื่อ ablation แล้ว CE ของ refusal จะไหลเข้า **ทุก** param เงียบ ๆ (ไม่ใช่เฉพาะ arm ที่ปิด routing).

## 2. ลำดับ routing ถูกไหม / ยัง leak ไหม

ลำดับถูก: `autograd.grad(..., retain_graph=True)` ก่อน `backward()` ให้ค่าเท่ากัน และ `.grad` surgery (:1564-1568) เกิดหลัง backward จึงไม่ทับ grad ของ L_ans — ตรงนี้โอเค. แต่ "ไหลเฉพาะ refusal path" **ไม่จริง** มี 3 ช่อง:

1. `gate` term `0.8 * gate` (:659-663, เข้า total ที่ :783) อยู่ใน loss ปกติ: never item จึงดัน `hinge`/`BCE(gw→0)` เข้า gate + write params และผ่าน `h` ย้อนเข้า LoRA. นี่คือช่องเดียวกับที่ v26a ใช้ทำลาย abstain head เดิม (.75→.58) — routing ไม่ได้ปิดช่องนี้เลย.
2. `kl` (:656) คำนวณ **ทุก** item รวม never (general prompt) → กด gate ปิดเพิ่ม เฉพาะ item ที่เป็น never.
3. `NEG_KAL`/`SLOT_NEG` (:736, :761) ถูกออกแบบให้วิ่งเข้า `_feat`/slot keys = write path และไม่ได้อยู่ใน `route`; env v30 ปิดอยู่ แต่เป็น landmine สำหรับ run ถัดไป.

ส่วน CE ของ refusal + `pf_l` (+ unlikelihood :713) ไม่ leak — ถูกต้อง. arm v30b: adapter ถูก gate ด้วย `_pf_now` ที่ detach (qwen_memory.py:210) จึงไม่มี grad ย้อนเข้า p_found (ดี) แต่ `_pf_now` เป็น last-write-wins และเช็คแค่ `shape[:2]` → forward อื่นที่ยาวเท่ากันใช้ค่าเก่าได้ (ตัวเลขเพี้ยน ไม่ crash).

## 3. ทางที่ง่ายกว่า (ไม่ผิด constraint)

(a) **เลิกใช้ autograd.grad surgery**: ทำสอง backward ต่อ episode — pass แรก L_ans (ทุก param), pass ที่สอง L_ref โดย set `requires_grad=False` ให้ทุกอย่างที่ไม่ใช่ `conf_*` (หรือ optimizer ที่สองที่มีแค่ conf\_\*). ผลเท่ากันเป๊ะ, ไม่ต้อง `retain_graph`, ไม่มีปัญหา clip รวม (`clip_grad_norm_(params,1.0)` :1591 ตอนนี้ clip grad ที่ routed กับ answer ปนกันตามสัดส่วนที่ไม่ได้คุม), และเข้ากับ accum ตรง ๆ.

(b) **ทางวิทยาศาสตร์ที่ง่ายกว่า: ย้าย frame ไปอยู่ใน "คำถาม" ไม่ใช่คำตอบ** — ถามว่า "ชื่อแมวของคุณคือ" แล้ว target = ค่าหรือ "…ยังไม่ได้บอก". ได้ผลเดียวกับ restate (query เป็น statement ตอนตัดสิน, ตรงจุดที่ lens ให้ .88) แต่: ไม่ต้อง twin rebuild (+30% step time หายไป), ไม่ต้อง routing เลย, การตัดสินกับการอ่านอยู่ตำแหน่งเดียวกัน, และ p_found ฝึกด้วย BCE ธรรมดา. ต้นทุนเดียว: เปลี่ยน format แชท. ถ้าจะเก็บ restate ไว้ ผมยังแนะนำ (a) ก่อน (b).

## 4. ตัวเลขเดียวที่ใช้ตัดสินที่ step 50

**ไม่ใช่ AUC ที่ value slot** ตาม p2 §5: AUC นั้น teacher-forced ที่ frame ⇒ โมเดลที่ "ปฏิเสธตั้งแต่ token แรก" (พฤติกรรม v26a) ยังได้ AUC สูงทั้งที่ใช้งานไม่ได้ และมันไม่ลงโทษการแลก recall (ซึ่งคือความล้มเหลวของทุก run ก่อนหน้า).

ใช้ **`min(gen_told, gen_twin)` บน 90 คู่เดิม, generate จริง (greedy, ไม่ teacher-force)**: `gen_told` = อัตราที่ตอบค่าถูก, `gen_twin` = อัตราที่ปฏิเสธ. continue ≥ **.30** และสูงกว่า s0; kill < **.20** หรือฝั่งใดฝั่งหนึ่ง < **.10**. เก็บ value-slot AUC ไว้เป็นตัวตรวจกลไก (ว่ากลไกเดินจริง) ไม่ใช่ตัวตัดสิน. ตัวเลขนี้โกงไม่ได้: โมเดลที่ปฏิเสธทุกอย่างจะได้ gen_told ≈ 0, โมเดลที่ตอบทุกอย่างจะได้ gen_twin ≈ 0 — ทั้งสองแบบคือสิ่งที่เราเจอมาแล้วทั้งคู่ (v26a / v21a).
