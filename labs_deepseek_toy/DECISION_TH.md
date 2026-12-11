# สรุปขั้น 1 (A + A′) และคำตัดสิน — 2026-12-06

ทดลอง 3 ตัวบน Mac CPU, state เท่ากันทุก arm = 1,740,800 params / 6.64 MiB, key lowrank (r+1≈17), rho .8, metric recall@cos≥.8

| # | การทดลอง | ไฟล์ | ผล |
|---|---|---|---|
| 1 | ridge vs MLP (online / offline) | `v2_toy_capacity.py` | ridge C50 **24.1** · MLP offline **90.5** · MLP online **0** |
| A | learned init (Reptile 300 tasks, 8 steps) | `v2_toy_metainit.py` | C50 **0** (dev recall .02 คงที่ทุก checkpoint) |
| A′ | เขียนเป็น session จาก buffer (4 passes/8 cues) | `v2_toy_sessions.py` | C50 **0** (cos .01–.16) |

## ทำไม MLP แพ้ — ไม่ใช่จำนวน step แต่เป็นลำดับการเขียน

ทดลองเพิ่มงบเขียนทีละขั้น:

| เงื่อนไข | N=16 | N=64 |
|---|---|---|
| เขียนทีละข้อ 128 steps/ข้อ | recall .01 | .00 |
| session 8 ข้อ × 256 passes (2048 steps/session) | .50 | .12 |

- ต่อให้ให้ **2048 gradient steps ต่อ session** ก็ยังได้แค่ .12 ที่ 64 ข้อ และยิ่งเขียนหลาย session ยิ่งทับของเก่า (by_age = 0 ทุก age)
- สาเหตุเชิงโครงสร้าง: **ridge สะสมแบบบวก** (outer product ใหม่ไม่ลบของเก่า) ส่วน **SGD เขียนแบบทดแทน** — ทุกครั้งที่เขียน session ใหม่ น้ำหนักที่จำ session เก่าถูกดันออก
- การจะให้ MLP ไม่ลืมต้องมีอย่างใดอย่างหนึ่ง: (a) rehearsal บนประวัติทั้งหมด = buffer โตไม่จำกัด (ผิด constraint) หรือ (b) meta-learned **anti-interference update rule** (orthogonal gradient / GEM / learned optimizer) ซึ่งเป็นงานวิจัยหลายวัน ไม่ใช่ prototype 100–250 step
- Reptile ล้มด้วยเหตุเดียวกัน: ที่ 8 steps inner loop ยังไม่มีสัญญาณ memorization ให้ amplify; พอเพิ่มเป็น 128 steps ก็ยังโดน interference ข้ามข้อ

## คำตัดสิน

**หยุดสาขา MLP ตามกฎหยุดของแผน** (ขั้น 1 ไม่ชนะ ridge ในเงื่อนไข write ที่ใช้ได้จริง) — ไม่ต้องใช้ Kaggle/Modal กับขั้น 2

ตัวเลขที่ทำให้การตัดสินนี้ไม่เสียดาย: เพดานที่ represent ได้ (ridge 6.64 MiB = 3.6 ข้อ/MiB ใน toy) สูงกว่าที่โมเดลจริงทำได้ (0.2 ข้อ/MiB ใน 43 MiB) **~18 เท่า** — แปลว่ายังมีช่องว่างใหญ่ที่แก้ได้ด้วย read path โดยไม่ต้องเปลี่ยน write rule เลย

## ทางไปต่อที่ถูกกว่า (eval-only ก่อน, ไม่ใช้ GPU เครดิต)

1. **oracle-slot read** บน v30g: บังคับอ่าน slot ที่เขียนจริง → ถ้า recall ฟื้น = ปัญหาอยู่ที่ retrieval
2. **effective rank ของ key ที่เขียนจริง** (SVD ของ K ใน multifact episodes) → ตรวจว่า toy (r=17) เป็นตัวแทนจริงหรือประเมินต่ำ
3. ถ้า 1–2 ชี้ที่ read path: ลดมิติต่อ slot 1024→256 + up-projection ⇒ slot เพิ่ม 4× ที่ไบต์เท่าเดิม, บังคับ key orthogonality (`SLOTK_ORTHO`), อ่าน top-k ตามโหลด (`ROUTER_BAL`) — ทั้งหมดมี flag อยู่แล้วในโค้ด

## สิ่งที่จะทำให้สาขา MLP กลับมาได้ (บันทึกไว้ ไม่ทำตอนนี้)

- learned optimizer / anti-interference update (เช่น orthogonal gradient projection ต่อ slot) ที่พิสูจน์ใน toy ได้ว่าเขียน 8–32 steps/ข้อแล้วไม่ลบของเก่า
- เกณฑ์: C50 ≥ 2× ridge ที่ 8 steps/ข้อ และ by_age ไม่เป็น 0

## ไฟล์ผล
`toy_results.json`, `metainit_results.json`, `session_results.json`, `run.log`, `metainit.log`, `session.log`
