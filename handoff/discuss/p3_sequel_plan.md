# p3 — แผนภาคต่อ (paper 2): จาก "Bound but Not Known" สู่ความจำระยะยาวที่มีความจุจริง
2026-12-06 · อ้างจากสถานะจริงในรีโป (ไม่มี compute ค้าง: Lightning ปิดแล้ว, ckpt อยู่บน HF `Jommarn/ltm-ckpts-public`)

## 0. เรายืนอยู่ตรงไหน (ตัวเลขที่ใช้ตัดสิน ไม่ใช่ความจำ)

paper 1 ปิดแล้ว (Zenodo DOI 10.5281/zenodo.24866763) และคำถามวิจัยข้อแรกตอบครบ:
- binding เกิดที่ L18 และอ่านได้ที่ value slot (gold value AUC .88–.90) แต่ **ตัดสินใจที่ token แรก** ซึ่งอ่านไม่ดี (.55–.58) → วินิจฉัย "ตัดสินผิดที่"
- หัว abstain เป็นคอขวดตัวหนึ่ง: retrain 7 พารามิเตอร์ pf AUROC .556 → .892 (3 seed: .892/.894/.893)
- v31b (หัว v31a + LoRA L19–23, memory แช่แข็ง): twin_gen held-out 438 คู่ recall .534, leak .089, **d′ 1.35** (v30g 1.05, v21a .55) — ผ่านเกณฑ์พฤติกรรม 3/5, พลาด AUROC .854<.86 และ ppl +2.4%>+2%
- **ความจุคือปัญหาจริง**: recall .48/.33/.28/.11/.04/.00 ที่ 4/9/18/36/75/151 ข้อ; ctx 0.8B ได้ .32/.51/.61/.36/.24/.31 โดย KV แค่ 38.6 MiB ที่ 151 ข้อ (state เราคือ 43 MiB)
- v32a (เทรน episode 16–40 ข้อ) ขยับ K=32 (.028→.069) แต่ทำ K=1 แย่ลง (.48→.32) → **ไม่ใช่แค่ปัญหาข้อมูลเทรน**
- LongMemEval oracle: mem .124 / ctx .354 / floor .064; abstention mem 1/30, ctx 18/30

ข้อสรุปทางวิทยาศาสตร์ที่ต้องพาไปต่อ: ที่ 43 MiB ตอนนี้เราเก็บได้ ~8–9 ข้อที่ recall 50% (≈0.2 ข้อ/MiB) ขณะที่ KV เก็บได้ ~26–30 ข้อในงบเดียวกัน (≈0.6–0.7 ข้อ/MiB) — **เรายังแพ้ KV ทั้งต่อข้อและต่อไบต์** นี่คือโจทย์ของภาคต่อ ไม่ใช่ "ทำ abstention ให้ดีขึ้น" (ข้อนั้นจบแล้ว)

## 1. คำถามเดียวของ paper 2 + metric หัวเดียว

> state ขนาดคงที่ที่ **เล็กกว่าหรือเท่างบ KV** จะเก็บข้อเท็จจริงได้มากกว่า KV ต่อไบต์ และคงอยู่ข้ามหลายร้อย session โดยไม่ต้อง prefill ประวัติซ้ำ ได้หรือไม่

metric หลัก (ประกาศก่อนเทรน, ทุก arm วัดเหมือนกัน):
- **C50 = จำนวนข้อเท็จจริงที่ recall ยัง ≥ .50** แล้วรายงาน **C50 ต่อ MiB ของ state** (ข้อ/MiB)
- เป้าขั้นต่ำ (ชนะ KV ชัด): **C50 ≥ 2.0 ข้อ/MiB** ที่ state ≤ 43 MiB (≈85 ข้อที่ 50%) = ~3× KV, ~10× ตัวเรา
- เป้าทะเยอทะยาน: 10 ข้อ/MiB (≈430 ข้อ) — ต้องบีบตัวแทนต่อข้อให้เหลือ ~100 KB
- ตัวคุมที่ต้องมีทุกตาราง: recall@facts 1..256, never-refusal@load, retention@age, stale-rate@update, **latency/prefill ms**, ppl/Belebele
- ตัวคุมงบไบต์ที่ต้องมี (f7 §C): ctx ที่ 43 MiB, BM25 top-k ที่ 43 MiB, **per-user LoRA fine-tune** (คู่แข่ง TTT ที่ตรงที่สุด และไม่ผิด constraint เพราะไม่ใช่ external store)

หมายเหตุ: ตัวเลข .411/.478 (n=90) ใช้เป็น screen เท่านั้น — f7 ยืนยันว่า n=90 และ CHECK ระหว่างเทรนหลอกตา ใช้ held-out 438/409 เป็นหลัก

## 2. ด่านที่ต้องผ่านก่อนเทรนอะไรทั้งสิ้น (แก้หนี้ paper 1 ที่กระทบ baseline) — eval อย่างเดียว, ~1 GPU-day

Hydrogen (h1) ชี้ถูกว่า v31a/v31b ยังไม่ถูกทดสอบในเงื่อนไขที่ occupancy เท่ากัน ซึ่ง**เปลี่ยนการเลือก baseline ของ paper 2**:

| # | งาน | ผ่านเมื่อ | ทำไมบล็อก paper 2 |
|---|---|---|---|
| D-1 | v31b + v30g บน `never_told` n=120 | v31b never-refusal ≥ v30g | ถ้าตก แปลว่า d′=1.35 มาจาก write-mass ไม่ใช่การรู้ว่า "ไม่เคยบอก" → baseline ต้องเป็น v30g และห้ามอ้าง d′ เป็นความสามารถ |
| D-2 | filler-matched twin (แทนข้อความที่ลบด้วยข้อความกลางยาวเท่า) 438 คู่ | d′ ลดไม่เกิน .15 จาก standard twin | ปิด limitation ที่ h1 W1 ยกเป็น Major |
| D-3 | clamp p_found ∈ {0,1} ที่ L18 บน v31b | decision เปลี่ยน ≥ .20 | พิสูจน์ว่า L19–23 ใช้ p_found จริง ไม่ใช่แค่แช่แข็ง L6–18 (h1 W2) |
| D-4 | ablation: LoRA19–23 จาก v21a ไม่แก้หัว; v30g-recipe จาก v31a | แยกได้ว่าอะไรให้ d′ | กัน reviewer ถามว่า "กำไรมาจาก freeze หรือหัว" |
| D-5 | v30g ×2 seed เพิ่ม, v31b ×2 seed | ช่วงข้าม seed รายงานได้ | ไม่งั้น abstract อ้างไม่ได้ |
| D-6 | v31b บน LongMemEval abstention + general guard ซ้ำ | รายงานเป็นตัวเลข | h1 ชี้ตรงว่า d′ ไม่ถูกทดสอบฝั่ง abstention จริง |

ต้นทุนต่ำ (eval + head retrain นาที) และทุกข้อเป็น MUST ของ f7 §A2 อยู่แล้ว — ทำก่อน ถ้าไม่ทำ ภาคต่อจะเริ่มจาก baseline ที่ตัวเองพิสูจน์ไม่ได้

## 3. ด่าน Localize (D0) — ห้ามออกแบบสถาปัตยกรรมก่อนรู้ว่าความจุหายที่ไหน

สมมติฐาน 3 ตัวที่ยังแยกไม่ออก และแก้ต่างกันสิ้นเชิง:
- **R (read/retrieval)**: เขียนถูกแต่หยิบ slot ผิด — read ใช้ router top-2 expert × top-2 slot (`SLOT_TOPK=2`, `SLOT_TAU=.25`, centred softmax; Model/nested_memory.py:544+)
- **W (write/consolidation)**: slot ชนกัน/EMA ทับ — consolidate เขียน 1 cue → 1 slot (nearest-key argmax, rate=clamp(Σw,1)), buffer ต่อ session แค่ `n_buffer=64` และ L18 มีเพียง 8×256=2048 slot
- **T (training)**: ประตู/คีย์ไม่เคยเห็นโหลดสูง (episode เทรน ≤10 ข้อ)

D0 = eval-only 4 probe บน v30g/v31b ที่ K=4/9/18/36 (ใช้ `length_sweep_common.build()` เดิม, seed เดิม):
1. **oracle-slot read**: บังคับให้อ่าน slot ที่เขียนจริง (ข้าม retrieval) → recall ฟื้นเท่าไร
2. **occupancy/collision**: จำนวน slot ที่ถูกใช้จริงต่อ episode, load สูงสุดต่อ slot, gate_consol mean, การกระจาย expert, สัดส่วน cue ที่เขียนทับ slot เดิม
3. **read-budget sweep ที่ inference อย่างเดียว**: `SLOT_TOPK` 2→4→8, `SLOT_TAU` .25→.10→.05 (ไม่เทรน; ระบุชัดว่าเป็น diagnostic ไม่ใช่ผลลัพธ์)
4. **consolidation fidelity**: value lens อ่านค่าจาก state ที่เพิ่ง consolidate ที่ K ต่าง ๆ → ถ้าอ่านได้แต่ retrieve ไม่ถึง = R; ถ้าอ่านไม่ได้ = W

**เกณฑ์ตัดสิน (เขียนก่อนรัน)**: oracle-slot ฟื้น ≥ 1.5× → R. read-budget sweep ฟื้น ≥ 1.5× (และ oracle ไม่ฟื้น) → R แบบถูกกว่า. ทั้งคู่ไม่ฟื้นแต่ค่าใน slot เพี้ยน → W. ค่าใน slot ถูกและ retrieve ถูกแต่ยังพัง → T.

## 4. สามเดิมพัน (เลือกตามผล D0) — ทุกข้อเคารพ constraint เดิม: no RAG, no external store, state คงที่, ไม่มี hand-coded gate

**B1 — Read path: งบเท่าเดิม แต่ slot มากขึ้นและอ่านกว้างขึ้น** (ถ้า D0 = R)
- ลดมิติต่อ slot 1024 → 256 + up-projection ที่เทรนได้ ⇒ slot เพิ่ม 4× ที่ไบต์เท่าเดิม (2048 → 8192 ที่ L18) นี่คือการซื้อความจุด้วยการบีบตัวแทน ไม่ใช่เพิ่ม state
- คีย์: บังคับ orthogonality ระหว่าง slot key (`SLOTK_ORTHO` มีอยู่) + router balance (`ROUTER_BAL`, aux-loss-free) เพื่อไม่ให้ 8 expert มีภาระไม่เท่า
- อ่านแบบ capacity-aware: top-k ตามโหลด ไม่ใช่ argmax เดียว และ consolidation ใช้ least-squares หลาย cue พร้อมกัน (`SLOT_LS=1` มีอยู่แล้วใน `_consolidate_ls`)

**B2 — Write path: เขียนแบบ delta/erase แทน EMA ทับ** (ถ้า D0 = W)
- ใช้ `update_rule="gdn2"` (มีอยู่) กับ slot write: erase เฉพาะทิศของคีย์ใหม่ → fact ใหม่ไม่ลบ fact เก่าที่อยู่ slot เดียวกัน
- buffer ต่อ session ใหญ่ขึ้น/หลายรอบ consolidate; เขียนเป็น fact-level ไม่ใช่ cue-level
- ต้องผ่านการทดสอบ update chain A→B→C (stale rate) ไม่ใช่แค่ recall

**B3 — Training distribution: curriculum โหลดผสม** (ถ้า D0 = T)
- v32a ล้มเพราะเทรนแต่ episode ยาว: ใช้ K ∈ {1,2,4,8,16,32} ผสมทุก batch, QA_MAX_ITEMS คงที่, และ**ประเมินที่ K เดียวกับที่เทรน**
- เพิ่มตัวรบกวน (distractor) แบบ LongMem: ข้อเท็จจริงคงที่ ~22 ต่อ user แต่ session 8→64 (แกน session = interference ไม่ใช่จำนวนข้อ)

**B0 (ทำได้ทุกกรณี, ถูกที่สุด)**: reallocate งบ 43 MiB — L12/L22 ถือตัวละ 12.5 MiB แต่ L18 ทำงานเกือบทั้งหมด (ablate L18 เพิ่มการตอบ, L12 ลด) ลอง **1 layer × 43 MiB (slots ×4)** เทียบ 3 layer เดิม ที่ไบต์เท่ากัน — เป็นการทดลองที่ตรงกับข้อสรุป paper 1 ที่สุด และถูกที่สุด

## 5. บันไดทดลอง (cheapest decisive first)

| ขั้น | อะไร | ผ่านเมื่อ | ต้นทุน |
|---|---|---|---|
| S0 | D-1..D-6 (§2) | ตามตาราง | ~1 GPU-day, eval ล้วน |
| S1 | D0 (§3) + B0 decision | รู้ว่า R/W/T + รู้ว่าการย้ายงบช่วยไหม | ~0.5 GPU-day, eval ล้วน |
| S2 | arm เดียวจาก B ที่ D0 ชี้, 100–200 step, seed เดียว | recall@36 ≥ .25, @18 ≥ .40, C50 ≥ 1.0/MiB, never-refusal ≥ .60, leak ≤ .10, ppl ≤ +2% | ~1.5 GPU-day |
| S3 | retention/interference: LongMem 8/16/32/64, age bins, update chain | forgetting slope ตื้นชัด, stale ≤ .10 | ~1 GPU-day eval |
| S4 | matched-budget baselines: ctx 43 MiB, BM25 43 MiB, per-user LoRA + latency/prefill table | C50/MiB ของเรา ≥ 2× ทุกตัว | ~1.5 GPU-day |
| S5 | 3 seeds, general guard, cross-user isolation, deletion ("forget X") | ตาม f7 §C S7/S8 | ~2 GPU-day |

รวม ~7–8 GPU-day ถึงจุดที่ตอบได้ว่า "ชนะหรือไม่" — ถ้า S2 ไม่ผ่านเกณฑ์ ให้หยุดและรายงานเป็น negative result แบบ paper 1 (ไม่ไล่ต่อแบบ v30)

## 6. สิ่งที่ **ไม่** ทำ (ตัดจาก f7 §A3 + h1)
- ไม่เปิด arm v30-style เพิ่ม, ไม่เทรน v30f/g ต่อ — E2 gate บอกแล้วว่าเป็นแค่ threshold shift
- ไม่ใช้ LME เต็มชุด / LoCoMo / RULER / needle-in-haystack เป็นหลักฐานความจำ
- ไม่รายงาน abstention เดี่ยว ๆ (always-refuse ชนะ) ต้องคู่กับ answer rate หรือ d′
- ไม่เทียบ ctx ที่ไบต์ไม่เท่ากันหรือโมเดลใหญ่กว่า
- ไม่เลือก ckpt จาก s50 อีก (v30e/f บทเรียน: s50 ดูดีแล้วจบที่ s100 แย่ลง) — primary = last, s50 รายงานแต่ไม่เลือก

## 7. ความเสี่ยงที่ต้องจองไว้ล่วงหน้า
1. **KV ถูกกว่าเราเสมอถ้าเราไม่บีบ**: ถ้า S2 ได้ C50 แค่ ~0.5/MiB paper 2 จะกลายเป็น "ทำไมไม่ใช้ context" → ต้องมี latency/prefill เป็นแกนที่สองตั้งแต่ต้น (memory อ่าน O(1) ต่อ token, ctx โตตามประวัติ) ตัวเลขนี้คือคำตอบเดียวที่ ctx สู้ไม่ได้
2. **per-user LoRA อาจชนะทุกอย่าง**: ถ้า LoRA เก็บได้มากกว่าและถูกกว่า ให้รายงานตรง ๆ แล้วเปลี่ยนจุดขายเป็น "ลบ/แก้/แยกผู้ใช้ได้แบบ O(1)" ซึ่ง LoRA ทำไม่ได้
3. **synthetic template ยังเป็นเพดานของข้ออ้าง**: S5 ต้องมี held-out slot types + free-form facts ก่อนอ้าง general long-term
4. **decode ที่ bf16 ทำให้ recall หายครึ่ง** (paper 1 ระบุ) → ทุกการเทียบต้อง fp32 หรือเทียบภายใน precision เดียวและระบุ

## 8. ต้องให้คุณตัดสิน 3 ข้อ ก่อนลงมือ
1. **ขอบเขต**: ทำแคบ "capacity only" (S0–S3, ~2 สัปดาห์, กระดาษสั้น) หรือ full v2 รวม retention+updates+public benchmark+seeds (~1 เดือน)?
2. **งบ state**: คง 43 MiB per-user (metric = ข้อ/MiB เทียบ KV ตรง ๆ) หรืออนุญาตลดเป็น 8/16 MiB เพื่อให้จุดขายเป็น "เล็กกว่า KV หลายเท่าแต่จำได้เท่า"?
3. **compute**: ใช้ Modal เป็นหลัก (เหมือน v30) หรือรอเปิด Lightning ใหม่? ตอนนี้ ckpt อยู่บน HF แล้ว ดึงกลับได้ทันที
