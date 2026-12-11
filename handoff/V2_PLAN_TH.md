# แผน v2: Deep (Titans-style) memory เพื่อแก้ความจุ — 2026-12-06

## เป้าหมายเดียว
ทำให้ recall ไม่ตกเป็นศูนย์เมื่อข้อเท็จจริงมาก ภายใต้กติกาเดิม: ขนาดคงที่ อยู่ในเลเยอร์ ไม่มี RAG ไม่มี slot ที่โตขึ้น
- ฐานปัจจุบัน (v30g, length sweep): recall .48/.33/.28/.11/.04/0 ที่ ~4/9/18/36/75/151 ข้อ
- **ผ่าน** ถ้า: recall ≥ .30 ที่ 36 ข้อ และ ≥ .15 ที่ 75 ข้อ, never-told refusal ไม่แย่กว่า v30g, state ต่อผู้ใช้ ≤ 43 MiB (เท่าเดิม)
- **เลิก** ถ้า: ขั้น 1 ไม่ชนะ ridge ที่ขนาดเท่ากัน → ไม่เทรนต่อ (ประหยัดเครดิต)

## สิ่งที่รู้แล้ว (ไม่ต้องวัดซ้ำ) — ดู handoff/discuss/q1_claude.md, r8_probe_results.md, r5_v19_v20_full.md
- key ของข้อเท็จจริงต่างข้อคล้ายกันมาก (cos .76–.86) → ทับกัน; บอกทีละข้อ .77 vs บอกพร้อมกัน .27
- write key ≠ read query (ridge re-solve ไม่ช่วย)
- slot เบลอ (cos .74–.91), router ใช้ 1–2/8 expert (v26a แก้บางส่วน)
- Titans แบบ **linear** (Muon, v19m) แพ้ ridge (v19c) ทุกตัวชี้วัด
- ฝึกบทสนทนายาวขึ้น (v32a, 16–40 ข้อ) ไม่เปลี่ยนรูปกราฟ (seed เดียว)
- **ยังไม่เคยลอง:** memory เป็น MLP ลึก (จุดเด่นจริงของ Titans/TTT)

## ขั้น 1 — ทดสอบของเล่น บน Mac CPU (ฟรี, ~1 ชม., ไม่ใช้ Qwen)
คำถาม: ที่ขนาด state เท่ากัน deep MLP memory จำคู่ (key,value) ที่ key คล้ายกัน (cos ~.8) ได้มากกว่า ridge ไหม
- สร้าง key สังเคราะห์ d=1088 ที่มี overlap ควบคุมได้ (cos .5/.8), value d=512; N = 4…512 คู่
- เทียบ: (a) ridge/RLS แบบที่ใช้อยู่ (b) Titans linear (c) MLP 2 ชั้น อัปเดตด้วย gradient ตอนเขียน (momentum + weight decay แบบ Titans), กี่ step ต่อการเขียน 1/4
- งบ state เท่ากัน (~18 MiB fp32 ของ L18)
- วัด: cos(read, value จริง) และ top-1 retrieval ระหว่าง N value; หา N ที่ recall 50% (C50)
- **ผ่านขั้นนี้ถ้า C50 ของ MLP ≥ 2× ridge** ที่ cos .8 → ไปขั้น 2 ; ถ้าไม่ → เขียนบันทึกผลลบ แล้วคิดทางอื่น (เช่น key decorrelation / pattern separation)
- ไฟล์: ops/evals/v2_toy_capacity.py (ยังไม่ได้เขียน)

## ขั้น 2 — ต้นแบบใน Qwen บน Kaggle (โควตารายสัปดาห์, T4×2)
- โค้ด: เพิ่ม `MEM_DEEP=1` ใน Model/nested_memory.py สำหรับ fast store ของ L18 (แทน/ขนานกับ SEM_RLS) — MLP W1,W2 ขนาดคงที่ต่อผู้ใช้, รีเซตต่อผู้ใช้, inner update ตอน flush_sem
- เริ่มจาก v30g (ดึงจาก HF Jommarn/ltm-ckpts-public — ดู ops/hf_archive/MANIFEST, restore.py)
- เทรน 100–250 step, curriculum ยาว (LONG_EP_MIN 16 / MAX 40), fp16, MEM_CKPT
- วัด: ops/evals/length_sweep_mem.py (กราฟความจุ) + twin_gen HOLDOUT=1 (recall/refusal/d′)
- 2 GPU = 2 แขน: (A) MEM_DEEP inner-step 1, (B) inner-step 4

## ขั้น 3 — เทรนจริงบน Modal (รีเซต 1 ม.ค., $30/บัญชี)
- เฉพาะถ้าขั้น 2 ผ่านเกณฑ์ข้างบน: แขนที่ชนะ 400 step + 2 seed, length sweep ถึง K=64, LongMemEval oracle, never_told
- ห้ามเริ่มก่อนส่ง TMLR (4 ม.ค.) เสร็จ และเก็บเครดิตบางส่วนไว้ตอบ reviewer

## ลำดับเวลา
| เมื่อ | ทำ |
|---|---|
| หลังอังคาร (โควตา Claude รีเซต) | ขั้น 1 บน Mac |
| สัปดาห์ถัดไป | ขั้น 2 บน Kaggle (ถ้าขั้น 1 ผ่าน) |
| 17 ธ.ค. | เช็ก arXiv endorsement (รหัส 69CSQ8) — draft หมด 19 ธ.ค. |
| 4 ม.ค. | ส่ง TMLR ก่อน (~/Desktop/BoundButNotKnown_TMLR_anonymous.pdf) |
| หลัง 4 ม.ค. | ขั้น 3 บน Modal (ถ้าขั้น 2 ผ่าน) |

## กติกาเดิม
บัญชี Kaggle เดียว (pornsirithabunsri) ; ไม่พิมพ์ token ; Mac = MPS/CPU eval ทีละงาน ; เก็บ checkpoint ทุกตัว (อัปโหลด HF) ; ไม่ทำ RAG/slot โต
