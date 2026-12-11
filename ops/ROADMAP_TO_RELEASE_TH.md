# แผนไปถึง "พร้อมเผยแพร่" (2026-12-03)

## เกณฑ์ปล่อย (ต้องผ่านทุกข้อ, วัดแบบเดียวกันทุกรุ่น)
| ตัววัด | v21a (อ่านคม, n=120) | เป้า |
|---|---|---|
| แต่งเอง (never_told invented) | .454 | < .10 |
| leak | .218 | < .05 |
| จำเรื่องที่บอก (never_told told_recall) | .521 | > .80 |
| chat_demo told | 13/16 | 16/16, never-told ปฏิเสธ 3/3 |
| capacity mf_6_8 | .272 | ไม่ลด |
| ข้อสอบภายนอก (PersonaMem-v2 แบบแก้แล้ว) | = สุ่ม | ชนะ no-memory ชัด |
| แยกผู้ใช้ (reset ระหว่างคน) | ยังไม่เทส | 0 หลุดข้ามคน |

## ขั้นตอน (ทีละตัวแปร, ตัดสินด้วยเกณฑ์ใน a14)
1. v22 (กำลังรัน) — ฝั่งคำถาม: near-miss refusal, NEG_KAL, UL_FULL → คาดว่าลด leak แบบสลับคน
2. v23 (พร้อม) — ฝั่งช่อง: router balance, key ortho, y_med read loss, SLOT_CONF, train=test sharp read
3. v24 — ความจำระยะสั้น + การแยกคำสำคัญ: JEPA_CTR, mask ช่องว่าง (SLOT_MASK_EMPTY), learned slot-key projection + NEG_KAL บน slot keys, แยก rank/salience ของ buffer
4. v25 — "ไม่เคยบอก X แต่บอก Y": clause-boundary near gate (a13 3c) หลังจาก refusal แม่นแล้ว
5. ข้อสอบภายนอก + ความเป็นส่วนตัว: PersonaMem แบบแก้ (a13 3d), LongMemEval subset (abstention/knowledge-update), เทส reset ข้ามผู้ใช้
6. เลิก gate_read ปิดกับคำขอแนะนำ (PersonaMem) — หลังข้อ 1–3 นิ่ง

## หลักการ
- ไม่เชื่อ CHECK ระหว่างเทรน (n=8/20); ตัดสินด้วย never_told n=120 + chat_demo + capacity เท่านั้น
- ทุกการเปลี่ยนเป็น env flag, มี unit test, ตรวจก่อนส่ง GPU
- ไม่ปล่อยโมเดลจนผ่านทุกเกณฑ์ และผู้ใช้อนุญาต
