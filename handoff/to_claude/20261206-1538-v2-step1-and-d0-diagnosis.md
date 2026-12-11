# สรุปงานระหว่างรอโควตารีเซต: ผลขั้น 1 (Toy MLP) + ด่าน D0-a / D0-b / D0-c ผ่าตัดความจุและเรขาคณิตจริงบน v30g

**จาก:** ผู้ใช้ + DeepSeek 4.1 Flash (Toy, D0-a, D0-b) + Gemini Carbon (audit โค้ด/คณิตศาสตร์, รัน D0-c และสรุปผล)  
**วันที่:** 2026-12-06 16:30  

---

## 1. งานอะไร
อ้างอิงแผน `handoff/V2_PLAN_TH.md` (ขั้น 1) และ `handoff/discuss/p3_sequel_plan.md` (ด่าน D0 Localize):
1. รัน Toy Capacity Test บน Mac CPU เพื่อตัดสินว่าจะไปต่อสาขา `MEM_DEEP` (Titans-style deep MLP memory) หรือหยุดตาม gate
2. รัน Diagnostic Probes บน checkpoint จริง `v30g` (`ops/ckpts/v30g/v30g_s100.pt`) ครบ 3 ด่าน (D0-a `strength_probe`, D0-b `slot_probe`, D0-c `init_geometry_probe`) เพื่อหาต้นตอที่แท้จริงว่าทำไม recall ตกเป็น `.48 / .33 / .28 / .11 / .04 / .00` ที่ `4..151` ข้อ และทดสอบเรขาคณิตของ Whitening + Spherical K-Means บน unseen episodes ก่อนแตะโค้ดเทรนจริง

---

## 2. สถานะ
- **`done` ทั้ง 4 การทดลองหลัก** (Toy Step 1 + D0-a `strength_probe` + D0-b `slot_probe` + D0-c `init_geometry_probe`)
- **คำตัดสินตาม Gate ของ `V2_PLAN_TH.md`:** **หยุดสาขา `MEM_DEEP` (ไม่ต้องเทรนขั้น 2 บน Kaggle)** และเปลี่ยนเป้า v2 มาปลุกคลัง Routed Slots + แก้ Key Effective Rank ตามหลักฐานเชิงประจักษ์ด้านล่าง
- **สถานะ Paper 1 (Zenodo / arXiv / TMLR):** **ปลอดภัย 100%** ตัวเลข capacity ไม่ใช่บั๊กจาก eval skew ไม่ต้องแก้ตารางหรือออก errata และโฟลเดอร์ `paper/tmlr/` ตรวจซ้ำแล้วไม่มีหลุดชื่อผู้แต่ง/ลิงก์ double-blind

---

## 3. ผลลัพธ์สำคัญ

### ก. ขั้น 1 — Toy Capacity Test (`d_k=1088, d_v=512`, งบเท่ากัน `1.74M params = 6.64 MiB fp32`)
- **ข้อค้นพบด้านวิธีวัด (สำคัญ):**
  1. `top-1` ใช้เป็นเกณฑ์ผ่านไม่ได้ (ที่ `N=64` Ridge ได้ `top-1 = 1.00` ทั้งที่ `cos` เฉลี่ยเหลือ `.51` เวกเตอร์เบลอจนถอดรหัสเป็นคำตอบไม่ได้) จึงเปลี่ยนมาใช้ **`recall @ cos(read, gold) ≥ 0.80`** และวัด `C50`
  2. ถ้ารันสุ่ม key อิสระใน $\mathbb{R}^{1088}$ แม้บวกแกนร่วม $\rho=0.8$ (`mode=indep`) เมทริกซ์ $G$ ยังคง full rank ทำให้ Ridge แก้ได้แม่น 100% ที่ `N=256` ตัวแปรที่ทำให้ Ridge พังคือ **Effective Rank ต่ำ (`mode=lowrank`, `r+1=17`)** ไม่ใช่แค่ค่า pairwise cosine

| เงื่อนไข (`lowrank, r+1=17, rho=0.8`) | `C50` (ข้อ) | `r@16` | `r@32` | `r@64` | `r@128` | หมายเหตุ |
|---|---:|---:|---:|---:|---:|---|
| `ridge` (`(G + λI)^-1`) | **24.1** | 1.00 | .16 | .00 | .00 | เพดานเชิงเส้นของ subspace มิติ 17 (= 3.6 ข้อ/MiB, สูงกว่าโมเดลจริง ~18×) |
| `mlp2off` (Offline SGD, 3000 steps) | **90.5** | 1.00 | 1.00 | 1.00 | .00 | **Expressive capacity ผ่าน (3.75× ridge)**; `mlp3off` ได้ 90.5 เท่ากัน |
| `mlp2` (Online, ≤8 steps/ข้อ) | **0.0** | .03 | .03 | .02 | .01 | **Write rule ตก** |
| `mlp2rep` (Online + replay buffer 64) | **0.0** | .16 | .00 | .00 | .00 | ติด ill-conditioning ของแกนร่วม `0.8u` (1st-order SGD vs 2nd-order Ridge) |
| `v2_toy_metainit` (Reptile, 8–128 steps) | **0.0** | .06 | .03 | .02 | .01 | *(หมายเหตุ audit: Reptile ไม่มี outer recall loss และไม่มี whitening หน้า MLP)* |
| `v2_toy_sessions` (8 ข้อ/session × 4–256 passes) | **0.0** | .00–.50 | — | .00–.12 | .00 | แม้ให้ 2,048 steps/session ก็ลืม session เก่า (`by_age = 0`) เพราะ Dense SGD เขียนทับน้ำหนักเดิม ต่างจาก Ridge ที่บวกสะสม |

---

### ข. ด่าน D0-a — ทดสอบ Train/Eval Skew ของ `expert_strength` (`strength_probe.py`)
- **สิ่งที่พบในโค้ด:** ตอนเทรน `_fade()` (`train_v4.py:1091`) ลดแค่ `M` ไม่เคยแตะ `expert_strength` (`= 1.0` ตลอดการเทรน) แต่ตอน eval `live_episode` เรียก `forget()` ลด `expert_strength *= exp(-0.02 * days)` โดยที่ `consolidate()` ไม่เคยรีเฟรชกลับ ทำให้ที่ `K = 1 / 4 / 8 / 16 / 32` ค่า strength ลดเป็น `1.000 / 0.945 / 0.833 / 0.691 / 0.422`
- **ข้อควรระวังสำคัญเรื่อง Dataset Snapshot:** `mem_v30g.json` ของ Paper 1 สร้างจาก `ops/localrun/dataset/multifact_test.jsonl` (**233 บรรทัด**, md5 `8d28c545eb92aba6151545535c2988ff`) ขณะที่ `dataset/multifact_test.jsonl` ปัจจุบันมี **234 บรรทัด** ทำให้ `build()` สุ่มได้คนละ scenario ถ้าจะเทียบตัวเลขชนกับ Paper 1 ต้องล็อกไฟล์ 233 บรรทัดเสมอ
- **ผลทดลอง (`base` vs `fix` บังคับคืน `expert_strength = 1.0` หลังทุก `forget()`):**

| `K` | ข้อเท็จจริงเฉลี่ย | `strength` (`base → fix`) | `recall` (`base → fix`) | `never_refuse` (`base → fix`) | `told_refuse` (`base → fix`) |
|---:|---:|---|---:|---:|---:|
| 8 | 35.7 | `0.833 → 1.000` | `.111 → .111` | `.250 → .208` | `.139 → .153` |
| 16 | 74.7 | `0.691 → 1.000` | `.042 → .042` | `.042 → .042` | `.125 → .139` |
| 32 | 150.7 | `0.422 → 1.000` | `.000 → .000` | `.083 → .167` | `.139 → .167` |

- **ข้อสรุป D0-a:** **สมมติฐาน `expert_strength` ถูกหักล้าง** (`Δrecall = 0.000` ทุก K) ตัวเลข Paper 1 แข็งแรง ไม่ต้องแก้ แต่ในโค้ด v2 ควรแก้ train/eval skew นี้ไว้ไม่ให้ค้างคา

---

### ค. ด่าน D0-b — ผ่าพิสูจน์คลัง Slots, Key SVD และ Read/Write Ablation (`slot_probe.py`)
**นี่คือผลที่เฉลยสาเหตุการพังของความจุทั้งหมดอย่างสมบูรณ์:**

#### 1) สถิติการใช้งาน Routed Slots (2,048 ใบต่อเลเยอร์) และ SVD ของ Key ใน `flush_sem` (L18)
| `K` | ข้อเฉลี่ย | L18 Unique Slots ที่ถูกแตะ (จาก 2048) | L18 `s0` โดนทับซ้ำ | `mean_consol_gate` (L12 / **L18** / **L22**) | Key `pr` | Key `erank` | พลังงานใน 17 แกนแรก (`e17`) | `rank90` / `rank99` |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 4.2 | **23.0** (`1.1%`) | `0.0%` | `.103` / **`.014`** / **`.000`** | 4.3 | 11.6 | 87.9% | 20.0 / 44.7 |
| 4 | 17.7 | **40.2** (`2.0%`) | `78.3%` | `.113` / **`.013`** / **`.000`** | 4.7 | 16.2 | 80.0% | 35.2 / 99.3 |
| 8 | 35.7 | **52.5** (`2.5%`) | `88.8%` | `.100` / **`.011`** / **`.000`** | 4.5 | **17.1** | **78.6%** | 40.5 / 126.7 |
| 16 | 74.7 | **65.0** (`3.2%`) | `95.0%` | `.109` / **`.012`** / **`.000`** | 4.7 | 18.2 | 77.7% | 43.5 / 143.5 |
| 32 | 150.7 | **69.7** (`3.4%`) | `95.2%` | `.106` / **`.007`** / **`.000`** | 5.0 | 19.8 | 76.3% | 47.0 / 156.0 |

- **Expert collapse (L18 ที่ K=32):** `expert_share = [0.000, 0.536, 0.028, 0.000, 0.038, 0.358, 0.000, 0.038]` — Expert 1 และ 5 เหมาไป **89.4%** ส่วนอีก 96.6% ของ 2,048 slots ไม่เคยถูกแตะเลยแม้แต่ตอนป้อน 151 ข้อ!
- **L22 `gate_consol = 0.000` ทุก K** (คลัง slot ของ L22 ขนาด 8 MiB ปิดตาย 100%) และ L18 `gate_consol` เปิดหรี่เพียง `~0.011`

#### 2) Read-time Ablation ที่ `K = 8` (6 episodes เดียวกับ Paper 1, 72 told / 24 never)
| เงื่อนไข (`cond`) | `recall` | `told_refuse` | `never_refuse` | `recall_oldest` | `recall_mid` | ความหมาย |
|---|---:|---:|---:|---:|---:|---|
| `base` | **`.111`** | `.139` | `.250` | `.133` | `.105` | ตรง Paper 1 เป๊ะ (`.111`) |
| **`m_zero`** (`M=0` ทุกชั้น เหลือแต่ `V` + `G_rls`) | **`.014`** | `.375` | `.208` | **`.000`** | `.018` | **พอลบ `M` ทิ้ง ความจำหายเกือบ 100% (ตอบถูกแค่ 1/72 ข้อ)!** |
| `no_overwrite` (first-write-wins บน `V`) | `.097` | `.403` | **`.625`** | `.133` | `.088` | กันทับ `V` ไม่ช่วย recall แต่ลด `||y_med||` จนปฏิเสธพุ่ง |
| **`oracle`** (ใช้ snapshot `V` ตอนจบ session `s` เฉพาะใบของ session นั้น) | **`.125`** | `.278` | `.250` | `.133` | `.123` | ต่อให้ `V` สะอาดเหมือนตอน `K=1` ก็ไม่ฟื้นกลับไป `.480` เพราะ `M` ไปอยู่ที่ `s=7` แล้ว |

#### 3) ข้อวินิจฉัยรวบยอด (Root Cause ของ `v30g`)
1. **การส่งไม้ต่อสู่ความจำระยะยาว (`consolidate` → Loop 2 `slot_values`) ล้มเหลวเกือบสิ้นเชิง:**
   - เพราะ `router` และ `slot_keys` สุ่มเริ่มต้นจากศูนย์ (`torch.randn`) บน hidden states ของ Qwen ที่มีกรวยแกนร่วมแคบมาก (`pr ≈ 4.5`) ร่วมกับการเขียนแบบ `.argmax()` (ไม่มี gradient) และการอ่านที่ `V=0` ให้ gradient เป็นศูนย์ ทำให้ 96.6% ของ slots ตายถาวรตั้งแต่วันแรก และ `gate_consol` ที่ L18/L22 หดเหลือ `.011 / .000`
2. **ภาระการจำเนื้อหาจริงตกไปอยู่ที่ Loop 1 (`M` = `SEM_RLS` Ridge 6.6 MiB ที่ L18) ก้อนเดียว:**
   - เมื่อตั้ง `M=0` (`m_zero`) ค่า recall ร่วงจาก `.111` เหลือ `.014` ทันที
   - และเนื่องจาก Key ที่เขียนลง `M` มี **Entropy Rank จริง `erank = 17.1` (`e17 = 78.6%`)** ก้อน Ridge `M` จึงชนเพดานเชิงเส้นที่ ~20–24 ข้อ (ตรงกับ Toy Ridge `C50 = 24.1` ที่ `r+1=17` พอดี!) แถมยังถูก `forget()` ลดสเกล `exp(-0.05 * days)` ข้าม session อีกด้วย

---

### ง. ด่าน D0-c — ทดสอบเรขาคณิต Anisotropy, Whitening และ Spherical K-Means ข้าม Episode (`init_geometry_probe.py`)
แยกข้อมูลแบบ **Episode-Disjoint** บน `K=16` (ฟิต `mu`, `W_zca`, และ K-Means บน Episodes `0..2` แล้ววัดบน **Unseen Held-out Episodes `3..5`** จำนวน `4,740` queries / `3,063` cues / `4,610` RLS keys):

1. **พิสูจน์ Shared Cone & Whitening บน Unseen Episodes:**
   - **Raw:** `h` (`pair_cos = +0.522`, `gram_pr = 3.4`), `x = in_norm(h)` (`pair_cos = +0.402`, `gram_pr = 5.6`), `bx` cues (`pair_cos = +0.464`, `gram_pr = 4.4`), `RLS keys` 1088-d (`pair_cos = +0.352`, `gram_pr = 5.4`, `rank90 = 49`, `e17 = 0.757`)
   - **Mean-Centered (`x - mu`):** ดึง `pair_cos` ลงเหลือ `+0.016..+0.019` ทันที และดัน `gram_pr` ของ `in_norm(h)` เป็น **`43.2`** (`×8`) และ `bx` เป็น **`65.2`** (`×15`)
   - **ZCA Whitening (`lam = 0.01`):** ไม่ overfit ข้าม episode — ดัน `gram_pr` ของ `RLS keys` พุ่งจาก **`5.4 → 303.4` (`×56`, `rank90: 49 → 415`, `e17: 0.757 → 0.126`)** และ `in_norm(h)` จาก `5.6 → 262.9`
2. **Rich-Get-Richer Collapse — `slot_keys` ที่เทรนแล้วของ `v30g` แย่กว่า `randn` สด 4–6 เท่า!**
   - บน `4,740` held-out queries เวกเตอร์สุ่ม `randn` ชนะ top-1 ได้ **`540 / 410 / 251` ใบ** (ที่ L12 / L18 / L22) แต่ `v30g` ที่เทรนเสร็จแล้วเหลือเพียง **`91 / 99 / 76` ใบ**!
   - สาเหตุ: `randn` มี `top1_cos_mean = 0.108 < SLOT_TAU (0.25)` ทุกใบ มีแค่ ~90 ใบที่บังเอิญชนะช่วงแรกแล้วถูก read gradient ดึงเข้ากลางกรวยข้อมูล (`cos_to_query_centroid_max` พุ่ง `0.113 → 0.373`) ผูกขาด `argmax` ตลอดกาล ส่วนอีก ~1,950 ใบมี `V = 0` จึงไม่ได้รับ gradient เลย
3. **ข้อค้นพบสำคัญที่เซฟการเทรน v2 — แยกวิธีแก้ Loop 1 (`ZCA`) ออกจาก Loop 2 (`Centered + Spherical K-Means`) และแก้ `bx` Mismatch:**
   - **เพดานอุดมคติทางสถิติ (Coupon-Collector):** สุ่มสม่ำเสมอ `4,740` queries / `3,063` cues ลง 2,048 ช่อง จะแตะได้สูงสุด `1,845.7` / `1,589.2` ใบ
   - **`Centered (x - mu) + Spherical K-Means` ชนะขาดบน Slot Addressing:**
     - โหมด **2-Stage (`8×256` ตรงสถาปัตยกรรมจริง):** เพิ่ม Active Slots บน held-out cues จาก **`95 → 922` ใบ (`×9.7`)** และบน queries เป็น **`1,385` ใบ (`×14`)**, ใช้ครบ **`8/8` Experts**, และได้ `top1_cos_mean = 0.797 / 0.648` (สูงกว่า `SLOT_TAU = 0.25` อย่างปลอดภัย)
     - โหมด **Flat `2048`:** แตะได้ **`1,467 / 2048` ใบ** บน queries (**79.5% ของเพดานอุดมคติ!**) และ **`1,134 / 2048` ใบ** บน cues
   - **คำเตือน: ห้ามใช้ Full ZCA บน Slot Addressing (`router` / `slot_keys`)!** เพราะเกิด 2 ปัญหาจริงใน D0-c:
     1. **พบ Write/Read Address Mismatch ในโค้ดเดิม (`nested_memory.py:412, 418, 834`):** ตอนอ่านค้น Slot ด้วย `x = in_norm(h)` แต่ตอนเขียนลง Buffer `bx` ดันเก็บ `bx_src = k_in = x + W_k22(kz)`! พอคูณ `W_zca` ที่ฟิตบน `x` เทอม `W_k22(kz)` ถูกขยายระเบิดตามแกน variance ต่ำ เหวี่ยง `85.1%` ของ `bx` เข้า Expert 7 ตัวเดียว (`2-stage cues` ร่วงเหลือ `382` ใบ)
     2. **Curse of Dimensionality กับ `SLOT_TAU = 0.25`:** หลัง Full ZCA ใน 1,024 มิติ ค่า `top1_cos_mean` บน cues หดเหลือ `0.141–0.278` (ต่ำกว่า `SLOT_TAU = 0.25` ของ `Softmax1`) ทำให้ประตูอ่านหรี่ดับ!

---

## 4. ไฟล์ผลลัพธ์และ Checkpoint ที่พร้อมใช้งานในเครื่อง
- **Checkpoint ที่ดึงลงมาไว้แล้ว (ไม่ต้องโหลดซ้ำ):**
  - `/Users/phonsirithabunsri/LongTearmMemory/ops/ckpts/v30g/v30g_s100.pt` (1.62 GB — ยืนยันจาก `push_public_and_clean.py:13` แล้วว่าเป็นไฟล์เดียวกับ `v30g_s100_last.pt` แบบ byte-for-byte)
- **สคริปต์และผลลัพธ์ทั้งหมด (อยู่ในโฟลเดอร์แยก ไม่ได้แตะ `Model/`, `train_v4.py`, `config.py`):**
  - Toy Step 1: `/Users/phonsirithabunsri/LongTearmMemory/work by deepseek 4.1 flash/v2_toy_capacity.py`, `v2_toy_metainit.py`, `v2_toy_sessions.py`, `RESULT_TH.md`, `DECISION_TH.md`, `toy_results.json`, `metainit_results.json`, `session_results.json`
  - D0-a (`expert_strength`): `/Users/phonsirithabunsri/LongTearmMemory/work by deepseek 4.1 flash/strength_probe.py`, `FINDING_STRENGTH_TH.md`, `probe_k8_papereps.json`, `probe_k16_32_fix.json`
  - D0-b (`slot_probe`): `/Users/phonsirithabunsri/LongTearmMemory/work by deepseek 4.1 flash/slot_probe.py`, `FINDING_SLOTS_TH.md`, `d0b/slot_stats.json`, `d0b/slot_ablate.json`, `d0b/slot_stats.log`, `d0b/slot_ablate.log`
  - D0-c (`init_geometry_probe`): `/Users/phonsirithabunsri/LongTearmMemory/work by deepseek 4.1 flash/init_geometry_probe.py`, `FINDING_GEOMETRY_TH.md`, `d0c/geometry_results.json`, `d0c/geometry.log`

---

## 5. วิธีวัดและข้อจำกัดของสภาพแวดล้อมบนเครื่อง Mac
- รันบน `mps` (`dtype=torch.float32`, `max_new_tokens=40`, ชุด env `V30G_ENV` ครบก่อน import โมดูล) ล็อกไฟล์ `ops/localrun/dataset/multifact_test.jsonl` (233 บรรทัด)
- **ข้อควรระวังบน Mac เครื่องนี้:** Python ใน `/opt/anaconda3` มีปัญหา ABI ชนกันระหว่าง `numpy 2.2.6` กับ `numexpr`/`bottleneck` ที่คอมไพล์กับ NumPy 1.x ทำให้เกิด warning ตอน import `transformers` และเกิด crash (exit 134/139) ตอน interpreter teardown หลังจบงาน — แก้ในสคริปต์ probe ด้วย `fh.flush(); os.fsync(fh.fileno())` แล้วปิดท้ายด้วย `os._exit(0)` จึงเขียนไฟล์ผลครบปลอดภัย 100%

---

## 6. ข้อเสนอถัดไปสำหรับ Claude (แผน v2 ฉบับผ่านการพิสูจน์ครบถึง D0-c)
1. **เก็บงาน Eval-only ของ Paper 1 / Baseline Gate ก่อนเทรน (`p3_sequel_plan.md` §2 D-1..D-6):**
   - วัด `v31b` บน `never_told` (n=120), filler-matched twins, และ clamp `p_found ∈ {0,1}` เพื่อล็อก baseline และเตรียมตัวเลขไว้ตอบ TMLR reviewers (ส่ง TMLR 4 ม.ค. ก่อนเริ่ม Modal ตามแผนเดิม)
2. **ออกแบบสถาปัตยกรรม v2 (บน Kaggle T4×2) โดยแก้ 4 จุดที่ D0-b + D0-c พิสูจน์แล้ว แทน `MEM_DEEP`:**
   - **(1) Loop 2 Addressing — ใช้ `Mean-Centering (x - mu_x)` + `Spherical K-Means Init` (ห้ามใช้ Full ZCA กับ Slots!):**
     - เก็บ buffer ค่าเฉลี่ย `mu_x` จาก `in_norm(h)` จริง แล้วใช้ `F.normalize(x - mu_x, dim=-1)` ทั้งใน `router` และ `_slot_qn`
     - ตั้งค่าเริ่มต้น `router` (8 centroids) และ `slot_keys` (256 centroids/expert หรือพิจารณายุบ router เป็น flat 2048 cosine keys เพราะ 2,048×1,024 matmul เล็กมากและ flat ชนะ 2-stage `1,467 vs 1,385` ใบโดยตัดความเสี่ยง router collapse ทิ้ง 100%) ด้วย Spherical K-Means บน `x - mu_x` + เปิด `ROUTER_BAL=1` และ `SLOT_LS=1` (`_consolidate_ls`)
   - **(2) แก้ Write/Read Address Mismatch ใน `NestedMemoryLayer` (`nested_memory.py:412, 418, 631, 834`):**
     - แยก address ของ cue ตอนเขียนออกจาก `W_k22(kz)` ให้ใช้ `x = in_norm(h)` พื้นที่เดียวกับตอนอ่านเป๊ะ (เก็บ `k_in` ไว้เฉพาะฝั่ง `_feat` ของ `M` หากต้องการ แต่ address ของ `slot_keys` ต้องตรงกันทั้งขาเขียนและขาอ่าน)
   - **(3) Loop 1 (`SEM_RLS`) Key Decorrelation (`gram_pr: 5.4 → 303.4`):**
     - สำหรับฝั่ง Linear Ridge `M` (ซึ่งไม่มี threshold `SLOT_TAU = 0.25`) การทำ **ZCA Whitening (`lam = 0.01..0.1`)** หรือ Mean-Centering บน key ก่อนเข้า RLS เพิ่ม effective rank จาก `49 → 415` (`rank90`) บน unseen episodes ทลายเพดานเชิงเส้น 24 ข้อโดยตรง
   - **(4) บังคับส่งไม้ต่อ Loop 1 → Loop 2 ตอนเทรน + จัดสรรงบ 43 MiB ใหม่ (`B0/B1`):**
     - ในลูปเทรน หลังเรียก `consolidate()` ให้สั่งล้าง `M = 0` ในสัดส่วนสูง (50%–100% ของ cross-session QA) + เปิด `YMED_READ=1` เพื่อบีบให้ `gate_consol` ต้องเปิดเขียนลง `slot_values` จริง ห้ามแอบพึ่ง `M` ข้าม session
     - ยุบงบ state จาก L22 (`gate_consol = 0.000`) และพิจารณาลดมิติ value ต่อ slot (`1024 → 256` + learned up-proj) เพื่อเพิ่มจำนวน slots ที่ L18 เป็น 4×–8× ภายใต้งบไบต์เดิม พร้อมแก้ `consolidate()` ให้รีเฟรช `expert_strength` ของช่องที่เพิ่งเขียน

---

## 7. อัปเดตล่าสุด (17:57): ยิงรันครบวงจรบน Kaggle T4×2 แล้ว (`pornsirithabunsri/ltm-v2-slots`)
ตามคำสั่งของผู้ใช้ เราได้สร้างชุดโค้ดแยกใน `ops/kaggle_v2_slots_src/` และส่ง Kernel **`pornsirithabunsri/ltm-v2-slots` (Version 1)** ขึ้นรันบน Kaggle T4×2 แล้ว (**ไม่ได้แก้ไขไฟล์ `Model/*` หรือ `train_v4.py` ในเครื่องหลักเลย** — ใช้ระบบแปะทับ `OVERLAY_B64` เฉพาะใน `/kaggle/working/ltm` ตอนรัน):

1. **Stage 1 — เก็บงาน Eval `S0` ของ Paper 1 ขนาน 2 GPU (`/kaggle/working/s0_evals/`):**
   - **GPU 0 (`v30g`):** `D-1` `never_told` (`n=120`) + `D-2` `filler_matched_twin` (`438` คู่ แทนข้อความที่ลบด้วยบทสนทนาทั่วไปยาวเท่าเดิม + รายงาน `d'`)
   - **GPU 1 (`v31b`, `CONF_X_OFF=1`):** `D-1` `never_told` (`n=120`) + `D-2` `filler_matched_twin` (`438` คู่) + `D-3` `p_found clamp ∈ {0, 1}` (`50` episodes) + `ls_v31b` (`K=1..16`)
2. **Stage 2 — Data-Driven Calibration บน `multifact_train_v8_nearmiss.jsonl` (`ops/kaggle_v2_slots_src/overlay/ops/evals/calibrate_v2_init.py`):**
   - คำนวณ `slot_mu` รายเลเยอร์ + ตั้ง `router` & `slot_keys` ด้วย 2-Stage Spherical K-Means บน `F.normalize(x - slot_mu)` + ปลดล็อก `gate_consol` (`bias = 0.5`, `weight *= 0.1`) + คำนวณ Joint `(k, q)` ZCA Whitening (`shrink = 0.15`) สำหรับ L18 `SEM_RLS`
   - สำหรับ **Arm B (`v2b`):** ตั้ง `slot_val_down` / `slot_val_up` (`1024 ↔ 256`) ด้วย Top-256 SVD จากเวกเตอร์ `target_y` จริงบนชุดเทรน
3. **Stage 3 — เทรนต้นแบบ v2 ขนาน 2 แขนบน T4×2 (`160 steps`, `accum=8`, `float16` + `MEM_CKPT=16`):**
   - **GPU 0 — `v2a` (Core Loop-2 Awakening, state `43.0 MiB`):** 2,048 slots × 3 ชั้น (`L12, L18, L22`) + `SEM_BX=x` + `SLOT_CENTER=1` + `ROUTER_BAL=1` + `SLOT_LS=1` + `SLOT_MASK_EMPTY=1` + `SLOT_CONF=1` + `STRENGTH_REFRESH=1` + `RLS_ZCA=1` + `YMED_READ=0.5` + `SLOTK_ORTHO=1.0` + `M_HANDOFF_P=0.60` (`45 days` Ebbinghaus fade บน `M` เท่ากันทั้ง told และ twin) + Mixed Curriculum (`LONG_EP_PROB=0.65, 8..32 ข้อ`)
   - **GPU 1 — `v2b` (Budget Reallocation `B0 + B1`, state `30.5 MiB`):** เหมือน `v2a` แต่ตัด `L22` ที่ตายทิ้ง (`MEM_EXTRA_LAYERS=12`) และขยาย `L18` เป็น **`8,192 slots × 256-d`** (`8 × 1024 × 256` = 8.0 MiB เท่าเดิมเป๊ะ)
4. **Stage 4 — วัดผลตัดสิน Gate อัตโนมัติท้ายรัน (`/kaggle/working/gate_evals/gate_v2{a,b}_best.json`):**
   - รัน `length_sweep_mem` ครบ `K = 1, 2, 4, 8, 16, 32` บนไฟล์ 233 บรรทัดของ Paper 1 + วัด `m_zero` ที่ `K=8` (ตรวจว่า `slot_values` จำเองได้เท่าไรเมื่อล้าง `M=0`) + วัด `twin_gen` held-out 438 คู่ พร้อมตัดสินเกณฑ์ `recall@K=8 ≥ .30` และ `recall@K=16 ≥ .15`
5. **คำสั่งดึงผลเมื่อรันเสร็จ (~5–6 ชม.):**
   - เช็กสถานะ: `/opt/anaconda3/bin/kaggle kernels status pornsirithabunsri/ltm-v2-slots`
   - ดึงผลและ ckpt: `/opt/anaconda3/bin/kaggle kernels output pornsirithabunsri/ltm-v2-slots -p ops/kaggle_out_v2_slots` (ถ้าผ่าน Gate ค่อยนำโค้ดใน `ops/kaggle_v2_slots_src/overlay/` มารวมเข้า `Model/` หลักและอัป ckpt ขึ้น HF)

---

## 8. อัปเดตเพิ่มเติม (18:20): ยิงแขนที่ 3 (`v2c` Routerless Flat 8,192 Slots) + ด่าน `D-6` บน Colab T4 (ใช้เครดิต 5.79 CU ที่จะหมดอายุวันนี้)
เนื่องจากเครดิต Colab จำนวน `5.79 CU` จะหมดอายุวันนี้ (และคิว L4/G4/A100 บน Colab เต็ม ได้เครื่อง `T4` ที่อัตรา `1.32 CU/hr` ≈ **4.38 ชม.**) เราจึงเปิดเซสชัน `v2l4` รันงานคู่ขนานกับ Kaggle ทำให้คืนนี้เราได้ทดลองครบ **3 แขนพร้อมกัน (`v2a` vs `v2b` vs `v2c`) + เก็บหนี้ `S0/D-6` ของ Paper 1 ครบชุด**:

1. **Stage 1 (`D-6` Paper 1 Debt):** รัน `general_check` เทียบ `v30g` vs `v31b` (วัด `ppl`, `general_acc`, `intrusion` บนเครื่องเดียวกัน) + รัน `v31b` (`CONF_X_OFF=1`) บน **LongMemEval Oracle ครบทั้ง 500 ข้อ** (รวม 30 ข้อ `_abs` abstention) → ดึงลง `ops/colab_out_v2c/d6/` ทันทีที่จบ Stage 1 (~30 นาที)
2. **Stage 2–4 (`v2c`: Routerless Flat `1 × 8,192 × 256-d` Slots ที่ L18 + `2,048` ที่ L12, ตัด L22, state `30.5 MiB`, `125 steps`):**
   - แก้จุดอ่อนสุดท้ายที่ D0-c ชี้ไว้ (ปัญหาขอบเขตระหว่าง 8 Experts ตอนเขียน vs ตอนอ่านในระบบ 2-Stage) โดยยุบ `L18` เหลือ `n_experts = 1, n_slots = 8192` ค้นหา Global Top-4 Cosine Centroids โดยตรง (`L18_FLAT_TOPK=4`) พร้อมสูตรลัด `O(D^2)` สำหรับ `SLOTK_ORTHO` (`||K^T K||_F^2 - S`)
   - มีสคริปต์เฝ้าบน Mac (`ops/colab_v2c/watch_colab.py`) คอยดึงผลทีละขั้นลง `ops/colab_out_v2c/` และมีระบบฉุกเฉินดึง checkpoint กลับก่อนปิด VM อัตโนมัติหากเครดิตลดต่ำกว่า `0.40 CU`
