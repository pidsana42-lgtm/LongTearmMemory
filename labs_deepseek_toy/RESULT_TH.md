# ผลขั้น 1 — toy capacity test (Mac CPU, 2026-12-06)

รัน: `python3 v2_toy_capacity.py` (330.7 วิ, ไม่ใช้ Qwen, ไม่ใช้ GPU)
ข้อมูล: key d=1088, value d=512, state เท่ากันทุก arm = **1,740,800 params / 6.64 MiB fp32**
metric: recall@.8 = สัดส่วนที่ cos(read, gold value) ≥ .80 · C50 = N ที่ recall@.8 ข้าม .50 (interpolate log2)

## ตารางผล (lowrank = effective rank r+1 ≈ 17, ตรงกับ key cos .76–.86 ที่วัดได้ในโมเดลจริง)

| mode | rho | arm | C50 | r@4 | r@16 | r@32 | r@64 | r@128 | r@256 |
|---|---|---|---|---|---|---|---|---|---|
| lowrank | .8 | ridge | **24.1** | 1.00 | 1.00 | .16 | .00 | .00 | .00 |
| lowrank | .8 | linear | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| lowrank | .8 | mlp2 (online, ≤8 steps) | **0** | .03 | .03 | .02 | .01 | 0 | 0 |
| lowrank | .8 | mlp2rep (online + replay buffer 64) | **0** | .00 | .16 | 0 | 0 | 0 | 0 |
| lowrank | .8 | mlp2off (offline, 3000 steps) | **90.5** | 1.00 | 1.00 | 1.00 | 1.00 | .00 | .00 |
| lowrank | .8 | mlp3off | **90.5** | 1.00 | 1.00 | 1.00 | 1.00 | .00 | .00 |
| lowrank | .5 | ridge | 24.1 | 1.00 | 1.00 | .16 | 0 | 0 | 0 |
| lowrank | .5 | mlp2off | **180.8** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | .00 |
| indep | .8 | ridge (control) | **>256** | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## ผลตัดสินตาม gate

- **capacity (มีทาง represent ได้จริง): PASS** — offline MLP 3.75× ridge (90.5 vs 24.1) ที่ rho .8, 2.4× ที่ rho .5
- **cheap write rule (เขียนไม่กี่ step): FAIL** — online MLP ได้ 0 และ replay จาก buffer 64 ก็ยังได้ 0

แปลว่า: **ความจุของ MLP สูงกว่า ridge จริง แต่ write rule แบบไม่กี่ gradient step จำอะไรไม่ได้เลย** — งานทั้งหมดอยู่ที่การเทรน write rule ให้เป็น learned init (TTT) ถ้าเสียบ MLP เข้าโมเดลตรง ๆ จะได้ 0 (ตรงกับที่ v19m linear แพ้ ridge มาก่อน)

## ข้อค้นพบที่เปลี่ยนวิธีวัด (สำคัญต่อขั้น 2)

1. **top-1 เป็น metric ที่โกงได้** — ridge ที่ N=64 ได้ top-1 = 1.00 แต่ cos เฉลี่ยแค่ .51 (read ทุกตัวชี้ไปทางค่าเฉลี่ย แต่ gold ยังเป็นอันดับ 1) ถ้าใช้ top-1 เป็น "recall" จะสรุปผิดว่า ridge จำได้ 64 ข้อ. ต้องใช้ **cos ≥ .8 ต่อข้อ** (ตรงกับ eval จริงที่คำตอบต้องมีค่าที่บอก)
   → ข้อนี้ควรเขียนใน paper 2 เป็นหมายเหตุวิธีวัด
2. **สมมติฐานในแผน (key คล้ายกัน → ridge พัง) ไม่จริงถ้า key อิสระ** — indep control: ridge recall 1.00 ที่ N=256 (เกิน max) เพราะ key 256 ตัว independent ⇒ G เต็ม rank ⇒ แก้ได้เป๊ะทุกข้อไม่ว่า cos เท่าไร. ตัวแปรที่ทำให้ ridge พังคือ **effective rank** ไม่ใช่ pairwise cos
   → แผนขั้น 1 ต้องวัดที่ mode=lowrank (r+1 = 17 มิติ) ตามที่แก้ไว้ในสคริปต์. ถ้ารันตาม plan ตรง ๆ (indep) จะได้ "ridge ชนะทุก N" แล้วตัดสาขาทิ้งผิดเหตุ
3. **cliff ไม่ใช่ curve เรียบ** — offline MLP (3000 steps ≈ 47 steps/ข้อที่ N=64) ผ่าน 64 ข้อ (r=1.00) แต่ตกเป็น 0 ที่ 128: C50 = 90.5 ไม่ใช่ "จำได้ไม่จำกัด". ต้องรายงานทั้ง C50 และ steps/ข้อ
4. **linear arm ไม่ได้ state เท่ากัน** — Titans linear = W เดียว 557k params (2.12 MiB) เทียบ ridge 1.74M (6.64 MiB); ห้ามใช้ผลนี้ตัดสิน linear แบบตรง ๆ (แต่ทิศทางตรงกับที่รู้แล้ว: linear แพ้ ridge)
5. **depth 3 ไม่ได้เพิ่มความจุ** — mlp3off C50 เท่า mlp2off ที่ rho .8 (90.5 เท่ากัน) ⇒ เพดานอยู่ที่ optimization/ขั้นตอน ไม่ใช่จำนวนชั้น

## เทียบกับโมเดลจริง (บริบทของเป้า)

- โมเดลจริง: ~8–10 ข้อที่ 50% ใน 43 MiB ≈ **0.2 ข้อ/MiB**
- toy ridge (เพดานของ read path แบบ rank 17): 24 ข้อที่ 50% ใน 6.64 MiB ≈ **3.6 ข้อ/MiB** (18× สูงกว่า)
- ⇒ ช่องว่างของโมเดลจริงไม่ใช่ "state เล็กเกิน" แต่เป็น **read/write rule ที่ยังไม่ถึงเพดานที่ represent ได้** (สอดคล้องกับ paper 1: คอขวดอยู่ที่การตัดสิน/อ่าน ไม่ใช่ขนาด)

## ข้อเสนอขั้น 2 (แก้จากผลนี้)

1. **ต้องมีขั้น pre-train ของ write rule** — เทรน MLP ให้ fit ได้ใน 30–60 steps/ข้อ ก่อน (offline บน distribution ของ episode) แล้วค่อยใช้ 8 inner steps ตอนเทรนโมเดล; ถ้าไม่มีขั้นนี้ ผลคือ 0 แน่นอน (ยืนยัน 2 รอบ: online และ replay)
2. **วัดด้วย recall@cos≥.8 ไม่ใช่ top-1** และรายงาน C50 + steps/ข้อ
3. **เพิ่ม arm `mlp2off` เป็น capacity reference** ในทุกการทดลอง เพื่อรู้ว่าเราขยับเข้าใกล้เพดานแค่ไหน
4. **ทดสอบ effective rank จริงของ key ในโมเดล** (จาก v30g ckpt: SVD ของ K ที่เขียนใน multifact episodes) — ถ้า rank สูงกว่า 17 มาก toy นี้ประเมินความจุต่ำเกิน; ถ้า rank ~17 แปลว่า read path ยังห่างเพดานจริง

## ไฟล์
- `v2_toy_capacity.py` — สคริปต์ (รันซ้ำได้: `python3 v2_toy_capacity.py`)
- `toy_results.json` — ผลดิบ (rows ต่อ config, seed, spec)
- `run.log` — log การรัน
