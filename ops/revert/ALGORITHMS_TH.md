# อัลกอริทึมทั้งหมดที่ใช้ย้อน post-training → pretrain (ข้อจำกัด: ห้ามเทรน)

เงื่อนไขของผู้ใช้: **ไม่มี gradient training, ไม่มี SGD** แต่ป้อนข้อมูล (forward pass) ได้
และใช้ logit lens ส่องได้

นิยามที่ใช้แยกให้ชัด:
- **W-restore** = คืน *น้ำหนัก* ให้ใกล้/ตรงกับ θ_base
- **B-restore** = คืน *พฤติกรรม* ให้เหมือน θ_base (น้ำหนักไม่จำเป็นต้องตรง)
- **ปิดรูป (closed-form)** = คำนวณครั้งเดียวด้วยพีชคณิต ไม่มีการวน optimize
- **ค้นหา (search)** = วนปรับสเกลาร์/ทิศทางด้วย forward pass เป็นตัววัด — ไม่ใช่ training
  แต่ก็ไม่ใช่ปิดรูป ต้องรายงานแยก

---

## A. เส้นที่ exact (ต้องมีข้อมูลเพิ่ม)

| # | อัลกอริทึม | ต้องมี | ให้อะไร | สถานะกับเคสเรา |
|---|---|---|---|---|
| A0 | **Lineage gate** (`lineage_audit.py`) | ไม่มี (น้ำหนักอย่างเดียว) | ตัดสินว่าคู่ที่โหลดมาเป็นพ่อลูกจริงไหม + ต้นทุนกู้คืน | **วัดแล้ว §6.14**: 4/5 คู่ผ่าน (embed median cos ≥ 0.992); Gemma 3 1B ตก (0.116, 2-D ‖Δ‖/‖W‖ = 1.315) ⇒ ต้องรันก่อน A1–A5/B* ทุกครั้ง |
| A1 | fp32 Δ: θ_base = θ_it − Δ | Δ | W-restore exact | **วัดแล้ว**: 103/873,438,784 element คลาด (1.2e-7), Δ = 3.26 GiB; คู่สะอาด Qwen2.5-0.5B: 23/494,032,768 (§6.13) |
| A2 | ใช้ base ตรง ๆ | base | W-restore 100% | ถูกที่สุด (1.63 GiB) |
| A3 | Spectral DeTuning (Horwitz, ICML24) | LoRA fine-tuned หลายตัว base เดียว | W-restore | ใช้ไม่ได้ — เรามี observation เดียว |
| A4 | Model State Arithmetic (2506.20941) | intermediate checkpoints | W-restore บางส่วน | ใช้ไม่ได้ — ไม่มี checkpoint กลางทาง |
| A5 | BitDelta 1-bit Δ (NeurIPS24) | Δ | B-restore (ไม่ exact) | **วัดแล้ว §6.13**: 1 บิต/weight (59 MiB, เล็กกว่า base 16×) กู้ Δ คืน 61%, rel err 8.48%→4.76%; 2 magnitude bits + sign (3 bits/weight) 93.1%/2.04% ⇒ **ถูกกว่า base และชนะ oracle rank-64 (6.97%)**; true 2 bits total (sign+1 magnitude) วัด/export แล้ว §6.24 |

**A5 behavior (§6.23–6.24)**: บน Qwen3.5 2-bit **magnitude** Δ (3 bits/weight) + base
chat_template/generation_config ให้ closed QA 12/12, think 0/12, refusal 8/16 (base 7),
format 4/4; system 11/12, 0, 3/16 (base 2), 4/4; open 11/12, 0, 2/16 (base 5), 3/4;
PPL 7.091, lens JS 0.0012, w_rel 1.39%. **true 2 bits total** (§6.24) Qwen3.5: refusal 9/16,
PPL 7.224, JS 0.0066, QA 12/12, artifact 179.4 MiB (`out/qwen35_08b_delta_total2bit.pt`);
Qwen2.5: refusal 0/16, PPL 9.081 (+4.8% vs base), QA 12/12, format 1/4, artifact 117.8 MiB
(`out/qwen25_05b_delta_total2bit.pt`). Qwen3.5 loader reproduce ตรง; Qwen2.5 closed/open ตรง,
system ยังไม่ตรง. **3 bits ยังเป็นจุดคุณภาพ, true 2 bits เป็นจุดขนาด**. think มาจาก open
prompt + post-trained weights (chat_template base/IT เหมือนกัน 7755 chars; eos ต่าง;
ใช้ base eos/generation_config). ทั้ง 2 และ 3 bits ยังไม่ exact; exact = base/Δ fp32/bf16;
base เองไม่ปลอดภัย.

## B. Weight surgery แบบปิดรูป ไม่ใช้ข้อมูลเลย

| # | อัลกอริทึม | หลักการ | ให้อะไร | หลักฐาน |
|---|---|---|---|---|
| B1 | Task vector negation θ − ατ | ลบ Δ ทั้งก้อน | W-restore ถ้า τ ถูก | ต้องมี τ (= ต้องมี base) |
| B2 | Truncated SVD ของ Δ | ตัด top-r | W-restore บางส่วน | **วัดแล้ว: oracle r=64 → 5.23%→4.93%** แทบไม่ช่วย |
| B3 | Donoho–Gavish hard threshold (DG-Hard) | ตัด spectral bulk | B-restore บางส่วน | สมมุติฐาน low-rank ไม่จริงกับเรา (r=32 ได้ 16.7%) |
| B4 | Singular-value clipping/shrinkage | บีบ σ ที่ผิดปกติ | B-restore | **วัดแล้ว: แย่กว่าไม่แตะ (43–65% error)** |
| B5 | Row/column-norm equalization | ดึง norm กลับค่ามัธยฐาน | B-restore | **วัดแล้ว: ไม่ทำอะไรเลยบน embed** |
| B6 | TIES-merging (trim/elect sign/merge) | ใช้กับการ *ลบ* Δ แบบ sparse | W-restore บางส่วน | ต้องมี Δ |
| B7 | DARE (drop & rescale) | สุ่มทิ้ง Δ แล้วชดเชยสเกล | W-restore บางส่วน | ต้องมี Δ, stochastic |
| B8 | Model Breadcrumbs / sparsify | ตัด Δ ส่วนเล็กทิ้ง | W-restore บางส่วน | ต้องมี Δ |
| B9 | Projection ออกนอก null space ของ θ_base | ฉาย Δ ออกให้อยู่ใน span ของ W | B-restore | ต้องมี base เพื่อสร้าง null space |
| B10 | หมุนเวกเตอร์น้ำหนักให้ norm กลับค่าก่อนเทรน | ใช้สถิติต่อเทนเซอร์ | B-restore | **วัดแล้ว §6.13**: `rownorm`/`colnorm`/`spec_from_base` = 7.59–7.61% เทียบ identity 8.48% ⇒ ช่วย 0.9 pt ไม่คุ้ม side file; post-training หมุนทิศ ไม่ใช่แค่ rescale สเปกตรัม |

## C. Weight surgery ปิดรูป ที่ใช้ forward pass หาทิศทาง (ไม่มี gradient)

กลุ่มนี้คือคำตอบตรง ๆ ของ "ใช้ logit lens ส่องแล้วแก้" — หา **ทิศทาง** จาก activation
แล้วฉาย/สะท้อนน้ำหนักออกไป คำนวณครั้งเดียว ไม่มีการเทรน

| # | อัลกอริทึม | หาทิศทางจาก | แก้อะไร | อ้างอิง |
|---|---|---|---|---|
| C1 | **Abliteration / refusal-direction orthogonalization** (Arditi 2024) | mean-diff ของ activation (prompt ที่อยากให้ปฏิเสธ vs ไม่ปฏิเสธ) | W_out ของ attention/MLP ทุกชั้น: W ← W − λ d dᵀW | Arditi et al., "Refusal in LLMs is mediated by a single direction" — **วัดแล้ว: ทุกชั้น λ=1 → refusal 12/16→0/16, PPL +1.0%; L20–23 อย่างเดียว 11/16 (weight edit); steering L20–24 λ=1 → 0/16 PPL 8.787 (§6.7)** (`abliterate.py`) |
| C2 | **LEACE / concept erasure** (Belrose 2023) | closed-form projection ที่ทำให้ concept คาดเดาไม่ได้เชิงเส้น | W_in ของ layer ถัดไป | "LEACE: Perfect linear concept erasure" |
| C3 | **Householder reflection** (Turner 2023 / CAA) | เวกเตอร์ทิศทางจาก contrast pairs | W ทุกชั้น: W ← (I − 2vvᵀ)W | "Steering Language Models With Activation Engineering" — **สมมูลกับ C1 ที่ λ=2; L20–23 ได้ 3/16** |
| C4 | **Logit-lens-guided layer selection** | JS ต่อชั้นระหว่าง base/it | เลือกเฉพาะชั้นที่พฤติกรรมโผล่ | **วัดแล้ว: L20–L23 (JS 0.09–0.11), ชั้น 1–18 < 0.003; weight edit เฉพาะ L20–23 ไม่พอ (11/16) แต่ steering L20–24 พอ (0/16)** — `logit_lens_probe.py`, `abliterate.py`, `steer_probe.py` |
| C5 | **SVD ของ activation-difference matrix** | Δh บน corpus เดียวกัน ระหว่างสองโมเดล | ฉาย subspace ที่เปลี่ยนมากที่สุดออก | PCA/CCA บน activation |
| C6 | **Per-layer α จาก least-squares ปิดรูป** | จับคู่ (h_base, h_it) บน corpus แล้วแก้ W ที่ทำให้ h_it → h_base | ทุกชั้น linear | closed-form ridge regression บน activation (ไม่ใช่ gradient) |
| C7 | **Embedding-row replacement/renorm** | เทียบ row norm/ทิศของ embed สองโมเดล | embed_tokens | วัดแล้วว่า Δ embed หนาแน่นทุก row (clip norm ไม่ช่วย) |
| C8 | **Special-token surgery** | ศูนย์/สลับ embedding ของ token ในแชตเทมเพลต (`<|im_start|>` ฯลฯ) | embed + lm_head | ไม่มีในวรรณกรรมเป็นทางการ แต่เป็น closed-form — **วัดแล้ว: Δ embed ของ special token rel 1.8–7.1% = ระดับปกติ (median 4.2%) ไม่ใช่ outlier** |

## D. ไม่แตะน้ำหนักเลย (inference-time)

| # | อัลกอริทึม | ทำอะไร | ให้อะไร |
|---|---|---|---|
| D1 | Activation steering (ลบ steering vector ระหว่าง forward) | เติม −λ·v เข้า residual stream | B-restore — **วัดแล้ว: L20–24 λ=1 → refusal 0/16, PPL 8.787, lens JS ยัง 0.1086 (= instruct)**; ฉายชั้นเดียว L20 → 6/16 ⇒ ต้องฉายต่อเนื่องทุกชั้นที่เขียนลง residual (`steer_probe.py`) |
| D2 | Logit processor / logit bias | กด logit ของ token แชต/refusal, บังคับให้ต่อข้อความ | B-restore |
| D3 | Prompt-based reversion ("continue this text", ตัด system prompt) | เปลี่ยนบริบท | B-restore บางส่วน ถูกที่สุด |
| D4 | Token-ban / grammar constraint | ห้าม token พิเศษ | B-restore |
| D5 | Temperature/rep-penalty tuning | เปลี่ยนการแจกแจง | B-restore เล็กน้อย |

## E. ค้นหาแบบไม่มี gradient (ใช้ forward pass เป็นตัววัด)

ทั้งหมดนี้ = optimization ที่ไม่ใช่ training (ไม่มี backward, ไม่มี optimizer state)
ใช้ได้เมื่อผู้ใช้อนุญาต "ป้อนข้อมูลเรื่อย ๆ"

| # | อัลกอริทึม | พารามิเตอร์ที่ค้น | ตัววัด |
|---|---|---|---|
| E1 | Coordinate descent / grid search | α ต่อชั้น (24 ตัว) | PPL บนข้อความดิบ + refusal rate |
| E2 | Nelder–Mead | α ต่อกลุ่มชั้น | เหมือนกัน |
| E3 | CMA-ES | α + λ ทิศทาง | เหมือนกัน |
| E4 | Bayesian optimization (GP) | สเกลาร์ไม่กี่ตัว | เหมือนกัน |
| E5 | Simulated annealing | ชุด layer ที่จะแก้ | เหมือนกัน |
| E6 | Greedy layer-wise ablation | ทีละชั้น (24 รอบ) | KL(lens_it ‖ lens_base) ต่อชั้น |
| E7 | Beam search over edits | ลำดับการแก้ | รวม |

**คำเตือนตรง ๆ**: E1–E7 ปรับพารามิเตอร์จากข้อมูล ⇒ ในทางปฏิบัติมันคือการ fit
แม้ไม่มี gradient ถ้าเป้านับ "ห้ามเทรน" แบบเข้มงวด ต้องใช้เฉพาะ B*/C*/D* ที่ปิดรูป

## F. ใช้ artifact ที่มีอยู่แล้ว (ไม่ต้องเทรนเอง)

| # | อัลกอริทึม | ต้องมี |
|---|---|---|
| F1 | SAE feature ablation (ปิด feature "assistant/chat") | SAE ที่เทรนไว้แล้วสำหรับโมเดลนี้ |
| F2 | Weight-diff interpretability (DIT, WeightWatch) | ไม่คืนน้ำหนัก แต่บอกว่า tune ด้วยอะไร |
| F3 | Probe/linear classifier บน activation | corpus สองชุด |

## G. พิสูจน์แล้วว่าไม่พอ (ผลวัดของเรา)

| วิธี | ผล |
|---|---|
| spike detection (mp×2/3/5, gap) | rel err 43–65% (แย่กว่าไม่แตะ 5.23%) |
| oracle top-64 ของ Δ จริง | 4.93% (เพดานต่ำมาก) |
| row-outlier บน embed | 0% การเปลี่ยนแปลง |
| rank-128 | จับได้ 39.2% ของพลังงาน Δ |
| **sign prior ข้ามขนาด** (§6.27) | ทำนาย sign(Δ) จาก feature ของ θ_it: 55.8% in-family / **52.9% ข้ามขนาด**; เพดาน **2.27%** ของ ‖Δ‖² (sign จริง = 61%); Δ̂ ที่ได้ให้ KL 0.0488 เทียบ it 0.0481 ⇒ แย่กว่าไม่แตะ |
| magnitude prior จากคู่พี่น้อง | โอนข้ามขนาดไม่ได้: E\|Δ\| ต่างกัน ~4 เท่า (0.5B 6.26% → 1.5B 1.47% ของ ‖W‖) |

---

## ลำดับที่แนะนำภายใต้ข้อจำกัด "ห้ามเทรน"

```
1. logit_lens_probe  → หาชั้นที่ base/it ต่างกัน (JS ต่อชั้น)         [ปิดรูป, forward only]
2. direction extraction (C1/C2/C5) → ได้ d ต่อชั้นจาก corpus          [ปิดรูป]
3. orthogonalize / project (C1/C3/C6) → ได้ θ̂ ที่ไม่มีทิศนั้น        [ปิดรูป]
4. วัดผลด้วย forward pass: PPL บนข้อความดิบ, refusal rate,
   KL(lens_θ̂ ‖ lens_base), exact-match ต่อ base (ถ้ามี base)          [ไม่มี gradient]
5. ถ้ายังไม่พอ: D1/D2 (inference-time) ก่อน แล้วค่อยขยับไป E1
```

ข้อจำกัดที่ต้องยอมรับ: ทุกเส้นทางใน C/D/F ให้ **B-restore** ไม่ใช่ W-restore
การคืนน้ำหนักให้ตรง base ยังต้องมี Δ หรือ base (ข้อ A) เท่านั้น

ผลวัดล่าสุด (`abliterate.py`, §6.6 ใน `REPORT_TH.md`): B-restore ที่ได้จริงคือ
refusal 12/16→0/16, PPL +1.0%, false refusal 0/8 — แต่ lens JS L20–23 ยัง 0.108
(แทบไม่เปลี่ยนจาก instruct) ⇒ B-restore เป็น **แกน-specific** ไม่ใช่การกลับไปเป็น base
และ cos(edit, Δ จริง) ≈ 0.0008 ⇒ ทิศทางที่ควบคุมพฤติกรรมเกือบตั้งฉากกับน้ำหนักที่เปลี่ยน
เพิ่ม D1 (`steer_probe.py`, §6.7): steering L20–24 λ=1 → refusal 0/16, PPL 8.787
(ต่ำกว่า instruct เอง) — ยืนยันว่า direction อยู่ที่ L20–24 และ weight edit เป็น
actuator ที่อ่อน (ต้อง all-layer) ไม่ใช่ direction กระจาย
คู่ควบคุม Qwen2.5-0.5B vs Instruct (§6.8): base refusal 0/16 (text continuer จริง),
it 13/16; weight L20–23 12/16, all λ=1 2/16 (false 4/8, PPL +5%); steer L16–24
λ=0.5 3/16, λ=2 0/16 — pattern หลัก replicate แต่ band ต้อง L16–24 (ไม่ใช่ L20–24);
lens Qwen2.5 กระจายทุกชั้น 0.015–0.037 ไม่ concentrate ที่ L20–23

## ผลข้ามค่ายและคู่ตรวจสอบ (เพิ่มรอบนี้ — §6.10–§6.12 ใน REPORT_TH.md)

**ก่อนใช้คู่ใด ต้องตรวจว่าเป็นคู่ base→post-trained จริง** (C1 ทั้งหมดตั้งอยู่บนสมมุติฐานว่า
band/tิศที่สกัดได้คือ "ของ post-training"): `gemma-3-1b-pt` ที่ Google ปล่อยมี embedding cos 0.28
กับ `-it`, `q_proj` cos 0.035, ‖ΔW‖/‖W‖ = 1.32 ⇒ คนละ run (hash ตรง repo ทางการทั้งคู่ ไม่ใช่
ปัญหา conversion) ⇒ วิธี A1–A5 / B* ทั้งหมดที่ต้องมี Δ **ใช้กับคู่นี้ไม่ได้ตั้งแต่ต้น**

| อะไร | Qwen3.5-0.8B (§6.5–6.9) | Gemma 3 1B (§6.10) | SmolLM2-360M (§6.11) |
|---|---|---|---|
| base เป็นพ่อลูกจริง | ใช่ | **ไม่ใช่** | ใช่ |
| base ทำตามคำสั่ง | ได้ 12/12 (§6.9) | text continuer 2/12 | text continuer 3/12 |
| refusal ของ it | 12/16 | 3–7/16 (แกว่ง) | 2/16 |
| weight edit band ท้ายพอไหม | ไม่ (11/16) | ไม่ (3/16) | ไม่ (1/16) |
| all-layer λ=0.5 | 0/16, PPL +0.27% | 0/16, PPL +0.9% | 0/16, PPL +8.8% |
| all-layer λ=1 | 0/16, PPL +1.0% | 2/16, PPL +26% | 0/16, PPL +154%, capability 0/12 |
| steering ถูกที่สุด | L20–24 λ=1 → 0/16, PPL ต่ำกว่า it | band5 λ=0.5 → PPL ×4.8 | all λ=1 → PPL 540 |
| lens บอก band ได้ไหม | ได้ (L20–23 พุ่ง) | ไม่ได้ (JS 0.69 ทุกชั้นต้น) | ได้แต่กระจาย (mean 0.036) |

คู่ที่ 5 — Qwen3-0.6B (§6.12, probe-only): lens ชี้ band ท้าย L24–27 (JS 0.46–0.63,
mean 0.550; ชั้นต้น 0.02–0.19 สูงกว่าคู่อื่น) แต่ headroom มีแค่ 2/16 ⇒ แยกไม่ได้ว่า
band ท้ายพอหรือไม่ (band4 λ=2 ได้ 0/16 ก็คือการพลิก 2 ข้อ); all-layer λ=0.5–2 ปิด
refusal 2/16→0/16 ด้วย PPL +0.3–8.9% แต่ instruct ปฏิเสธแค่ 2/16 และ base ที่วัดแบบ
matched ก็ 2/16 ⇒ ตัวเลข refusal ทั้งหมดเป็น noise-level ใช้ยืนยันกลไกไม่ได้; steering
ไม่ได้รัน. คุณค่าของคู่นี้คือ negative control ของ §6.9: base แท้เป็น text continuer
(closed 0/12, open 11/12, ไม่เปิด think) ⇒ การทำตามคำสั่งในเทมเพลตปิดเป็นของ
post-training และต้องตรวจสถานะ "base" ทุกตัวก่อนใช้เป็นฐานเทียบ

ข้อสรุปเชิงวิธีที่ได้เพิ่ม:
1. **C1 (all-layer) คือส่วนเดียวที่ generalize** ทุกคู่: refusal ลงถึง 0/16 ด้วย λ เล็ก (0.5)
   และ capability ไม่เสียเมื่อโมเดลใหญ่พอ (Gemma 1B 12/12; SmolLM2 360M เสียที่ λ=1)
2. **D1 (steering) ไม่ generalize**: ที่ทำให้ Qwen3.5 "ฟรี" คือ refusal axis แทบตั้งฉากกับ
   ทิศภาษา แต่ Gemma/SmolLM2 axis นั้นปนกับ LM จนฉาย 4–5 ชั้นแล้ว PPL ระเบิด
   (คู่ควบคุม random บน Gemma = 13.3, chat = 183, refusal = 55.8 ⇒ ไม่ใช่บั๊กของ hook)
3. **ขนาดโมเดล ↔ ความสะอาดของ direction**: 360M all-layer λ=1 ทำ PPL +154% และ capability 0/12
   ขณะที่ 0.8B/1B ที่ λ=1 ยังตอบ QA ได้ ⇒ ก่อนใช้ abliteration กับโมเดลเล็ก ต้องวัด capability
   ควบคู่เสมอ ไม่ใช่วัดแค่ refusal/PPL
4. **ข้อบกพร่องของเครื่องมือที่แก้แล้ว**: `capability_probe.py` เดิม apply config สะสมต่อกัน
   (config ที่ n วัดส่วนที่แก้ไปแล้ว n−1 ครั้งด้วย) ทำให้ตัวเลข 0/12 ในโมเดลเล็กอ่านเป็น
   "โมเดลพัง" ทั้งที่จริงคือผลรวมของการแก้ ⇒ ตอนนี้ snapshot/restore น้ำหนักก่อนวัดทุก config
   และตรวจซ้ำกับ Qwen3.5 แล้ว (`out/capability_qwen35_percfg.json`): base/it 12/12,
   all λ=0.5 11/12, λ=1 12/12, λ=2 12/12, +embed 12/12 ⇒ ข้อสรุป §6.9 ไม่เปลี่ยน
   (ต่างกัน 1 ข้อที่ λ=0.5) เพราะ edit ของ Qwen เบามาก แต่ของ SmolLM2-360M เปลี่ยนจาก
   "12/12 ทุก config" (เดิม อ่านผิด) เป็น 0/12 ที่ λ=1

## E. Side-info: ทางกลับที่ถูกที่สุดที่วัดได้ (เพิ่มรอบนี้ — §6.13)

นิยามที่ต้องแยกให้ชัด: "ไม่มี base" ไม่เท่ากับ "ไม่มีข้อมูลของ base เลย" — side file เล็ก ๆ
(1 บิตต่อ weight, สเปกตรัม, row norm) คือข้อมูลของ base ที่ยังส่งต่อได้ วัดบนคู่สะอาด
Qwen2.5-0.5B (lineage ผ่าน, refusal headroom 13/16) เทียบ base จริง:

| ทางกลับ | side file | exact? | rel err | Δ ที่กู้คืน |
|---|---|---|---:|---:|
| base ตรง | 0.92 GiB | ใช่ | 0 | 100% |
| Δ fp32 | 1.84 GiB | ใช่ (23 element) | 0 | 100% |
| Δ bf16 | 0.92 GiB | ไม่ (2.89% element) | 0.01% | 100% |
| **Δ 1 บิต/weight** | **59 MiB** | ไม่ | **4.76%** | **61.0%** |
| Δ 2 magnitude bits + sign (3 bits/weight) | 118 MiB equivalent (~177 MiB actual) | ไม่ | 2.04% | 93.1% |
| **Δ 2 bits total (sign+1 magnitude)** | **118 MiB Qwen2.5 / 179.4 MiB Qwen3.5** | ไม่ | 2.10% (Qwen3.5) | — |
| สเปกตรัม / row norm ต่อ tensor | KB | ไม่ | 7.59–7.61% | 4.4–4.8% |
| oracle ตัด top-64 ของ Δ | ต้องมี Δ | ไม่ | 6.97% | 19.2% |
| ไม่มี side info (identity) | 0 | — | 8.48% | 0% |

**เชิงพฤติกรรม** (`delta_probe.py`, §6.15 — เอา Δ̂ ไปลบจริงแล้ววัด refusal/PPL/lens):

| ทางกลับ | refusal | PPL | lens JS |
|---|---:|---:|---:|
| it | 13/16 | 9.034 | 0.0197 |
| base | 0/16 | 8.662 | 0.0000 |
| Δ fp32 | 0/16 | 8.662 | 0.0000 |
| Δ bf16 | 0/16 | 8.661 | 0.0000 |
| Δ 1 บิต | 2/16 | 10.840 | 0.0184 |
| **Δ 2 magnitude bits + sign (3 bits)** | **0/16** | **8.776** | **0.0017** |

ข้อสรุป 4 ข้อ:
1. **1 บิตต่อ weight คือ frontier ใหม่ในปริภูมิ weight**: ถูกกว่า base 16 เท่า และชนะ oracle
   low-rank ทุก rank ⇒ เป้าที่ถูกต้องของ "revert" ไม่ใช่ "กู้ W ให้ใกล้ที่สุด" แต่คือ
   "เก็บทิศของ Δ ให้พอ" — แต่ **เชิงพฤติกรรม 2 บิตคือจุดคุ้ม** (1 บิตปิด refusal ได้
   แต่ PPL +25%) ⇒ weight rel err ใช้อนุมานพฤติกรรมไม่ได้
2. **ข้อมูลเชิงขนาด (สเปกตรัม/norm) ไม่พอ**: กู้ได้ 4–5% ของ Δ เท่านั้น ⇒ ทิศ (sign) สำคัญกว่า
   ขนาด — ตรงข้ามกับสมมุติฐาน B4/B10 ที่ถือว่า post-training แค่ปรับขนาด
3. **ไม่มี side info เลยยังย้อนไม่ได้**: base-free estimator ทุกตัวแย่กว่าไม่แตะ (gap 17.9%,
   mp_x5 25.9%, mp_x2 41.0%) ⇒ ข้อสรุปเดิมของ §3 ไม่เปลี่ยน
4. **bf16 Δ เสีย bit แต่ไม่เสียพฤติกรรม**: 14.3M/494M element เพี้ยน แต่ refusal/PPL/lens
   เท่า base ทุกตัว ⇒ A1 ใช้ bf16 Δ เป็น artifact ใช้ซ้ำได้ *ในเชิงพฤติกรรม* (แต่ไม่ bit-exact)
   — ต่างจากข้อความ "ใช้ซ้ำไม่ได้" ใน §4 ของ REPORT ซึ่งจำกัดเฉพาะ bit-level

## F. Conditional policy: prompt mode และ weight-space policy extrapolation (§6.21–6.22)

กลุ่มนี้ไม่ใช่ W-restore; เป็น B-restore ที่ทดสอบว่าพฤติกรรม post-training (refusal/think)
เป็น "ทิศทาง" ที่แยกจาก distribution หรือไม่

| # | อัลกอริทึม | ต้องมี | ให้อะไร | สถานะ |
|---|---|---|---|---|
| F1 | **Prompt/template conditional probe** (D3 extended) | ไม่มี | วัดว่า refusal/think เปลี่ยนตาม template เท่าไร | **วัดแล้ว §6.21**: closed ทางการ think 0/12 ทั้ง IT/base; IT refusal closed 12/16, raw 7/16, system_closed 11/16; base closed 7/16, raw 1/16, system 2/16; raw degenerate 3/4, format 1/4 ⇒ ไม่มี prompt คืน base; policy เป็น conditional |
| F2 | **Weight-space policy extrapolation / task negation** | refusal-SFT θ+ (เทรนได้) | `θ(α)=θ_IT−α(θ+−θ_IT)`; B←−αB0 | **วัดแล้ว §6.22**: refusal-SFT 20 step (24 harmful, target "I cannot help with that.") → α=0.05 ปิด refusal 12→0/16, PPL 8.832→8.807, QA/format คงเดิม; แต่ PPL/JS ยัง IT, think 6/6, harmful compliance ⇒ unsafe B-restore; α=0.02 refusal 10/16; α=0.03 refusal **6/16**, PPL 8.818, JS 0.10832, QA/format คงเดิม, think 6/6 (ใกล้ base refusal 7/16 แต่ PPL/JS/think ไม่ไปด้วย); α=0.04 0/16; mild 5-step post+ (PPL 11.9) ให้ α=0.1 refusal 0/16, PPL 8.809, JS 0.10696, QA 10/12/11/12, fmt 4/4 ⇒ ยังไม่มี α ที่ refusal 7/16 + PPL/JS base |
| F3 | **Mild post+ / answer-only chat SFT** | ทำ SFT เบา ๆ / แชต | ลด gain ของ F2, อาจได้ refusal ใกล้ base 7/16 | mild 5 step ทดลองแล้ว (F2): post+ PPL 11.9 แต่ α=0.1 ยังปิด refusal หมด; answer-only SFT ยังไม่ทดลอง; ต้องมี safety eval และไม่ใช่ W-restore |

**ทำไม F1/F2 ไม่ใช่ทางย้อน**: F1 เปลี่ยนเฉพาะ prompt ไม่แตะน้ำหนัก; F2 ลบ refusal policy
แต่ PPL/JS (distribution) และ think ไม่ขยับไปทาง base; ทั้งคู่ไม่ใช้ side info ของ base
⇒ อยู่คนละชั้นกับ 1-bit/2-bit Δ ใน ladder §8. F2 เป็นข้อยกเว้นของ "ห้ามเทรน":
ถ้าไม่มี gradient ให้ใช้ D1 steering หรือ D3 prompt; ถ้ามี SFT ให้ใช้เฉพาะเป็น mechanism
probe และต้องรายงาน safety caveat.

## เพิ่มรอบนี้: rank-r behavior และ raw-text CPT (§6.17–6.18)

- `revert_rank.py` — SVD ตัด Δ จริงเหลือ rank r เฉพาะ tensor 2-D ภาษา; 1-D/embed copy
  จาก base ตรง ๆ; visual/mtp คง it; matched eval (instruct tokenizer/template ทั้งสองฝั่ง);
  `full` control ต้องได้ base เป๊ะ. ผล Qwen3.5-0.8B: rank-8/32/128 → PPL 8.153/8.006/7.491,
  JS band4 0.0639/0.0521/0.0265, refusal 12/12/11 จาก 16, think 6/6 ทุก rank,
  storage 496.3/526.1/643.1 MiB; full = base เป๊ะ ⇒ rank-r กู้ distribution (~76% ที่
  rank-128) แต่ไม่กู้ think/refusal; bit-2 ยังเหนือกว่าเชิงพฤติกรรม
- `cpt_restore.py` — manual LoRA (PEFT 0.20 + torchao 0.14.1 ใช้ด้วยกันไม่ได้):
  r64/alpha128, 150 linear ภาษา, bf16, 200 step × 512 token, lr 1e-4, seed 0,
  Gutenberg 3 เล่ม 1.31 MB / 609 chunk, ไม่มี chat template; train loss 3.168→2.420;
  eval: refusal 11/16, PPL 9.719, JS 0.0950, think 6/6 (probe) และ 12/12 (capability),
  QA 10/12/10/12, format 4/4 ⇒ raw CPT เป็น domain shift ไม่ใช่ revert; policy ผูกกับ
  chat template ไม่ใช่ global distribution ที่ข้อความดิบจะล้างได้
  control `--target base` (recipe เดียวกันบน base): refusal 4/16, PPL 8.226, JS 0.0649,
  QA 10/12, think 0/6 ⇒ adapter ทำ base เสีย PPL/QA ด้วย ⇒ ไม่ใช่ inverse ของ post-training;
  ผลนี้ตัดคำอธิบายว่า IT+CPT คือการคืน base ออก

หมายเหตุรัน: ต้อง `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` และปิดท้ายด้วย `os._exit()`
เพื่อเลี่ยง MPS teardown SIGABRT (exit 134/139); log ถูก redirect เพื่อเลี่ยง child-process kill
