# งานที่เกี่ยวข้อง + วิเคราะห์: ย้อนน้ำหนัก post-training กลับเป็น pretrain

คำถาม: จากน้ำหนักของโมเดลที่ผ่าน SFT/RL แล้ว จะย้อนกลับไปเป็นน้ำหนัก pretrain ได้ไหม
คำตอบจากงานวิจัยทั้งหมด + การวัดของเรา: **ได้ก็ต่อเมื่อมีข้อมูลเพิ่มเติมจากตัวน้ำหนักนั้น**
และในเคส Qwen3.5-0.8B ข้อมูลที่ขาดคือทั้ง Δ ที่ exact หรือ base เอง

---

## 1. แผนที่งาน (5 สายที่เกี่ยวข้อง)

### สาย A — Task arithmetic / task vectors
- **Ilharco et al., "Editing Models with Task Arithmetic" (ICLR 2023, arXiv:2212.04089)**
  นิยาม τ = θ_ft − θ_pre แล้วแก้โมเดลด้วย θ + λτ / θ − λτ ("task negation")
  ผล: negation ลด accuracy ของ task เป้าหมายได้ 45.8 จุด บน ViT-L/14 โดย control task แทบไม่เปลี่ยน
  **ข้อจำกัดที่สำคัญกับเรา: ต้องมี τ อยู่แล้ว** — ซึ่งในเคสนี้เท่ากับต้องมี base
- **Ortiz-Jimenez et al., "Task Arithmetic in the Tangent Space" (NeurIPS 2023, arXiv:2305.12827)**
  ถ้าทำ linearized fine-tuning (tangent) การ negation ได้ผลดีกว่ามาก — เครื่องหมายว่า
  *การแยกส่วนได้ (disentanglement) มาจากความเกือบเชิงเส้นของ update* ซึ่ง post-training จริงไม่ใช่แบบนั้น
- **TaLoS, "Efficient Model Editing with Task-Localized Sparse Fine-Tuning" (arXiv:2504.02620)**
  ข้อสังเกตที่ตรงกับเราที่สุด: "**for T5 models, all methods … face significant challenges in
  Task Negation … negating specific language tasks without substantially impacting the control
  task accuracy is inherently more difficult than in vision models**"
  ⇒ งานสายนี้ยอมรับเองว่า negation บนภาษาไม่เวิร์กเท่า vision
- **"When is Task Vector Provably Effective for Model Editing?" (arXiv:2504.10957)** — พิสูจน์ว่า
  task negation ได้ผลภายใต้ *conceptual setting ที่ task เป็น pattern แยกกันชัด*; ไม่ใช่ทฤษฎีที่บอกว่า
  ย้อน post-training เต็มรูปแบบได้

### สาย B — กู้คืนน้ำหนัก pre-fine-tuning (เข้ามาใกล้คำถามที่สุด)
- **Horwitz et al., "Recovering the Pre-Fine-Tuning Weights of Generative Models"
  (Spectral DeTuning, ICML 2024, arXiv:2402.10208)**
  กู้ **น้ำหนัก pre-FT ได้ exact** ด้วยการแยกตัวประกอบ low-rank แบบวนซ้ำ — **แต่ต้องมี LoRA
  fine-tuned model หลายตัว** ที่ base เดียวกัน (ข้อมูล = Δ หลายครั้ง, ไม่ใช่ครั้งเดียว)
  นี่คือหลักฐานว่า identifiability มาจาก *จำนวน observation* ไม่ได้มาจากตัวน้ำหนักตัวเดียว
- **DG-Hard / "Spectral Unforgetting" (arXiv:2605.20296)**
  ใช้ทั้ง W_base และ W_ft, มอง Δ = low-rank task signal + IID-like noise แล้วตัดด้วย
  Donoho–Gavish hard threshold ⇒ **ยังต้องมี W_base** และสมมุติฐาน low-rank ของ Δ
  (สมมุติฐานนี้พังกับเคสเรา — ดู §2)

### สาย C — Δ ของ full fine-tuning มีแรงค์เท่าไร (ตัวเลขที่ตัดสินเรื่องทั้งหมด)
- **BitDelta, "Your Fine-Tune May Only Be Worth One Bit" (NeurIPS 2024)**
  "**Deltas from full parameter fine-tuning are fairly high rank, making low-rank
  approximations difficult**" — และเสนอเก็บ Δ แค่ 1 bit เพื่อ *serving* (compression ไม่ใช่ inversion)
- **"LoRA vs Full Fine-tuning: An Illusion of Equivalence" (NeurIPS 2025)**
  full FT ไม่เกิด "intruder dimensions" แบบ LoRA; โครงสร้าง Δ ต่างกันเชิงคุณภาพ
- **"Rank Measures of Fine-Tuning Updates Need a Noise Baseline" (arXiv:2610.22438, 2026)**
  รวบรวมว่า "real updates are full rank in the strict sense"; spectrum ของ full-FT
  "looks like that of the pretrained one plus low-magnitude Gaussian noise" (รายงานจาก Biderman et al. 2024)
- **"Weight Spectra Induced Efficient Model Adaptation" (arXiv:2505.23099)** — FT ขยาย top singular
  values และหมุน dominant subspace; ส่วน non-dominant นิ่ง

### สาย D — คืน "พฤติกรรม" โดยไม่คืนน้ำหนัก
- **"Crafting Reversible SFT Behaviors in LLMs" (SFT-Eraser, arXiv:2605.06632)**
  ย้อนพฤติกรรม SFT ด้วย activation matching; เกณฑ์สำเร็จคือ suppression +
  "distributional reversion **toward the base model**" ⇒ ต้องมี base เป็นเป้า
- **"Does Fine-Tuning Undo Activation Steering?" (EMNLP 2026)**
  พฤติกรรมกลับมาได้ **โดยที่ weight edit ถูกย้อนเพียง 0.4%** (cosine 0.071 กับ −E)
  ⇒ พฤติกรรม ≠ น้ำหนัก; สองอย่างนี้แยกกันได้จริง
- **Patching Fine-Tuned LLMs with a Single Instance (ICLR 2026)** — คืน safety ด้วยตัวอย่างเดียว
  (training intervention ไม่ใช่ weight inversion)
- **SAFETUNE (EMNLP 2026 demo)** — จัดหมวด intervention: HARDEN / RECOVER (task arithmetic, RESTA)
  / UNLEARN (NPO, RMU) / STEER — ทุกตัวใน RECOVER ที่อ้างว่าคืนสภาพได้ ล้วนใช้ τ = θ_aligned − θ_base

### สาย E — กู้คืนจากประวัติ/data ไม่ใช่จากน้ำหนัก
- **Model State Arithmetic (arXiv:2506.20941)** — ใช้ intermediate checkpoint เพื่อ undo อิทธิพลของ datapoint
- **"Approximating Language Model Training Data from Weights" (arXiv:2506.15553)** — ต้องมีทั้ง base และ final
- **"Learning to Interpret Weight Differences" (DIT, ICLR 2026)**, **"Watch the Weights" (arXiv:2508.00161)**
  อ่าน Δ เพื่อ *บอกว่า* fine-tune ด้วยอะไร — ทิศทางที่ทำได้จริงโดยไม่มีการย้อนน้ำหนัก

---

## 2. เอาตัวเลขของเราวางเทียบ literature

| ข้ออ้างในงาน | ตัวเลขของเรา (Qwen3.5-0.8B, 873.4M params) | สรุป |
|---|---|---|
| "Δ ของ full FT มีแรงค์สูง" (BitDelta) | rank-1 = 2.1%, rank-32 = 16.7%, rank-128 = 39.2% ของ ‖Δ‖² | ตรงกัน — และของเราแย่กว่าที่คาด |
| "spectrum = spectrum ของ pretrained + noise" (Biderman, ตาม arXiv:2610.22438) | ‖Δ‖/‖W‖ เฉลี่ย 5.3% (LM), กระจายทุก role 4–9% | ตรงกัน |
| DG-Hard: "Δ = low-rank signal + noise" | ถ้าเป็นจริง rank-32 ต้องได้ >70%; ได้ 16.7% | สมมุติฐานใช้กับเคสนี้ไม่ได้ |
| task negation ได้ผลบนภาษา (TaLoS) | estimator ที่ไม่ใช้ base แย่กว่าไม่แตะ (5.23% → 43–65%) | ตรงกัน — negation ต้องมี τ |
| Spectral DeTuning กู้ exact ได้ | ด้วย observation เดียว (Δ ก้อนเดียว) กู้ไม่ได้; ด้วย Δ fp32 กู้ได้ exact | ยืนยันว่า identifiability มาจากหลาย observation |

**สรุปเชิงเปรียบเทียบ**: งานที่ *อ้าง* ว่าย้อนได้ทั้งหมดอยู่ภายใต้เงื่อนไขข้อมูลที่เราไม่มี
(มี τ / มี base / มี LoRA หลายตัว / มี checkpoint กลางทาง) ไม่มีงานไหนอ้างว่าย้อน
post-training จากน้ำหนักตัวเดียวได้ — และการวัดของเราอธิบายว่าทำไม

## 3. ทำไมย้อนไม่ได้ (เหตุผลเชิงข้อมูล)

ให้ F: θ_base → θ_post เป็นแผนที่ที่ขึ้นกับข้อมูล SFT + seed + optimizer state
1. **ไม่ injective**: θ_base หลายตัว map ไปยัง θ_post เดียวกันได้ (โดยเฉพาะเมื่อ regularization/early-stop)
2. **Δ แทบไม่จำกัดแรงค์**: 873M พารามิเตอร์, Δ ที่ rank-128 ยังเหลือ 61% ของพลังงาน
   ⇒ ไม่มี "subspace ของ post-training" ให้ฉายออก (นี่คือสิ่งที่ทำให้ DG-Hard/task negation ใช้ไม่ได้)
3. **การบวกกันของค่าที่ปัดเศษ**: base/instruct เป็น bf16 (mantissa 8 bit)
   Δ ใน fp32 ยัง exact 103/873,438,784 element; Δ ใน bf16 พัง 18.15M element (2.08%)
   ⇒ แม้มี Δ แต่ถ้าเก็บเป็น bf16 ก็ย้อนไม่ได้ exact
4. **ขนาด**: Δ fp32 = 3.26 GiB > base bf16 = 1.63 GiB ⇒ แม้ในทางทฤษฎี การเก็บ Δ ไม่มีทางชนะการเก็บ base

## 4. สิ่งที่ทำได้จริง (เรียงตามความคุ้มค่า)

1. **มี base → ใช้ base** (exact 100%, ถูกที่สุด)
2. **มีแค่ ckpt post-trained + ต้องการ exact base** → `revert_exact.py` เก็บ Δ fp32
   (exact 99.999988%, ใหญ่เป็น 2 เท่าของ base)
3. **ต้องการ "พฤติกรรม" pretrain แต่ไม่มี base** → เป็นงานเทรน ไม่ใช่งาน weights
   - SFT-Eraser / activation matching (ต้องมี base เป็นเป้า)
   - continued pretrain บน corpus ใหญ่ (ไม่มี base ก็ทำได้ แต่ผลเป็น "โมเดลใหม่" ไม่ใช่ base เดิม)
4. **ต้องการรู้ว่าโมเดลถูก tune ด้วยอะไร** → DIT / WeightWatch (อ่าน Δ ไม่ใช่ย้อน Δ)

## 5. ช่องว่างที่ยังไม่มีใครทำ (และเป็นจุดที่โปรเจกต์นี้ต่าง)

- **Bit-level accounting ของ invertibility**: literature พูดถึง "high rank" แบบคร่าว ๆ
  แต่ไม่มีใครรายงานว่า *มีกี่ element ที่ย้อนกลับได้ exact* เมื่อเก็บ Δ ในแต่ละ dtype
  (ของเรา: 103/873M สำหรับ fp32, 18.15M พังสำหรับ bf16)
- **Observation-count experiment**: Spectral DeTuning ต้องการ LoRA หลายตัว — คำถามที่ยังเปิดคือ
  ถ้ามี SFT Δ เพียง 1 ครั้ง (full FT) จะประมาณ base ได้แค่ไหน *ในเชิงพฤติกรรม*
  (เราวัดเชิงน้ำหนักแล้วว่า 5.23% → 4.93% ด้วย oracle rank-64 ⇒ เพดานต่ำมาก)
- **Dense-Δ negation บนภาษา**: TaLoS บอกว่า negation บนภาษายาก แต่ยังไม่มีงานที่วัดว่า
  "ยากเพราะ Δ dense" หรือ "ยากเพราะ task ไม่แยกจากกัน" — ตัวเลข rank curve ของเรา
  ชี้ไปทางแรก

## อ้างอิง (ลิงก์)

- Ilharco et al. 2023 — https://arxiv.org/abs/2212.04089
- Ortiz-Jimenez et al. 2023 — https://arxiv.org/abs/2305.12827
- TaLoS 2025 — https://arxiv.org/abs/2504.02620
- Task vector theory 2025 — https://arxiv.org/abs/2504.10957
- Spectral DeTuning (ICML 2024) — https://arxiv.org/abs/2402.10208
- DG-Hard / Spectral Unforgetting — https://arxiv.org/abs/2605.20296
- BitDelta (NeurIPS 2024) — https://arxiv.org/abs/2402.10127
- LoRA vs Full FT (NeurIPS 2025) — https://arxiv.org/abs/2410.21228
- Rank measures need a noise baseline — https://arxiv.org/abs/2610.22438
- Weight spectra — https://arxiv.org/abs/2505.23099
- SFT-Eraser — https://arxiv.org/abs/2605.06632
- Does FT undo activation steering (EMNLP 2026) — https://aclanthology.org/2026.emnlp-main.567
- Model State Arithmetic — https://arxiv.org/abs/2506.20941
- Data approximation from weights — https://arxiv.org/abs/2506.15553
- Watch the Weights — https://arxiv.org/abs/2508.00161
- SAFETUNE — https://aclanthology.org/2026.emnlp-demos.73
