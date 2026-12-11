# พบความผิดปกติ: expert_strength ลดเฉพาะตอน eval ไม่ลดตอนเทรน

ตรวจจากโค้ดจริง (ไม่ใช่การคาดเดา) 2026-12-06

## ข้อเท็จจริงจากโค้ด

| จุด | โค้ด | ผล |
|---|---|---|
| เทรน | `_fade()` train_v4.py:1091 | ลดแค่ `_grad_state` M, `S.zero_()` — **ไม่แตะ `expert_strength`** |
| เทรน | ไม่มี `mem.forget()` ในลูปเทรนเลย (grep ทั้ง repo) | `expert_strength` = 1.0 ตลอดการเทรน |
| eval | `live_episode` train_v4.py:1340 / eval_nested.py:78,88 | เรียก `mem.forget(gap)` เมื่อข้ามวัน |
| forget | nested_memory.py:524 | `expert_strength *= exp(-0.02 * days)` |
| consolidate | `_consolidate_own` :568-657, `_consolidate_ls` | เขียนแต่ `V` **ไม่คืนค่า strength** |
| reset | `_reset_own` :505 | คืน 1.0 เฉพาะตอนล้างความจำ |

ผลคือ strength เป็นฟังก์ชันลดลงของจำนวนวันรวม = จำนวน session K และ **โมเดลไม่เคยเห็นค่านี้นอกจาก 1.0 ตอนเทรน**

## ขนาดจริง (คำนวณบน episode ชุดเดียวกับ length_sweep)

| K | ข้อเท็จจริง | strength ตอน eval | recall ที่ paper 1 รายงาน |
|---|---|---|---|
| 1 | 4.2 | 1.000 | .48 |
| 2 | 9.0 | 0.980 | .33 |
| 4 | 17.8 | 0.945 | .28 |
| 8 | 36.8 | 0.833 | .11 |
| 16 | 75.5 | 0.691 | .04 |
| 32 | 158.7 | 0.422 | .00 |

## ทำไมมันกัดแรงกว่าที่เห็น

- `nested_memory.py:848`: `y_med += we * expert_strength[e] * read_e` แล้ว `mem_raw = y_fast + y_med` — y_med ถูกลด แต่ y_fast ไม่ลด → fusion เอียงไปทาง context
- `||y_med||` ถูกใช้เป็น confidence feature `c6` ใน abstain head → ตอน strength ต่ำ โมเดลทั้ง "จำไม่ได้" และ "ไม่มั่นใจ" พร้อมกัน
- ตรงกับที่ paper 1 เจอ: ที่ 151 ข้อ recall = 0 และ abstention ผิดทาง

## ข้อสรุปที่ซื่อสัตย์

เส้น recall ที่ตกตามจำนวนข้อ **เป็นของผสม 2 อย่าง**:
1. ขีดจำกัดจริงของ retrieval/representation (เห็นได้ชัดช่วง 18–36 ข้อที่ strength ยัง .95)
2. artifact จาก train/eval skew ที่โตตาม session (ช่วง 75–151 ข้อที่ strength .69/.42)

สัดส่วนของสองอย่างนี้ — **วัดแล้ว: ข้อ 2 เป็นศูนย์ ดูหัวข้อ "ผลจริง" ด้านล่าง** (คืน strength = 1.0 ไม่กู้ recall เลย)

## ผลจริง (2026-12-06, ckpt v30g_s100.pt บน Mac/mps)

### ก่อนอื่น: ต้องใช้ episode ชุดเดียวกับ paper

`mem_v30g.json` สร้างจาก dataset สำเนาเก่า **233 บรรทัด** (`ops/localrun/dataset/multifact_test.jsonl`)
ปัจจุบัน `dataset/multifact_test.jsonl` ถูกเพิ่มเป็น 234 บรรทัด ทำให้ `build()` เลือก scenario ต่างกัน 4 จาก 6 ตอน
(`n_facts` = 33,46,34,39,34,35 แทน 33,35,34,44,35,33) → ตัวเลขเทียบกันไม่ได้
สคริปต์มีความสามารถ `PROBE_DATA=<path>` บังคับไฟล์ได้

### base ตรงกับ paper (ยืนยันว่า setup ถูก)

K=8, 6 episode, 72 told / 24 never, max_new=40, strength เฉลี่ย 0.833:

| ตัวชี้วัด | paper `mem_v30g.json` | probe base |
|---|---|---|
| recall | .111 | **.111** |
| told_refuse | .139 | **.139** |
| never_refuse | .208 | .250 (ต่าง 1 ข้อ) |
| recall_oldest | .133 | **.133** |
| mean_facts | 35.7 | **35.7** |

### base vs fix

| K | strength base → fix | recall base → fix | never_refuse base → fix | told_refuse base → fix |
|---|---|---|---|---|
| 8 | 0.833 → 1.000 | .111 → **.111** | .250 → .208 | .139 → .153 |
| 16 | 0.691 → 1.000 | .042 → **.042** | .042 → .042 | .125 → .139 |
| 32 | 0.422 → 1.000 | .000 → **.000** | .083 → .167 | .139 → .167 |

(K=16/32 รันเฉพาะ `fix`; คอลัมน์ base คือ `mem_v30g.json` หลังยืนยันแล้วว่า base ตรงที่ K=8 บน episode เดียวกัน)

### ข้อสรุป: สมมติฐานผิด

**strength ที่ลดตาม session ไม่ใช่สาเหตุของ capacity collapse** — คืนค่าเป็น 1.0 ทั้งตอนอ่านแล้ว recall ไม่ขยับเลย
ที่ K=16/32 (base .042/.000 → fix .042/.000) และ never_refuse ก็ไม่ฟื้น (K=16 คงที่ .042 = โมเดลไม่ปฏิเสธเหมือนเดิม)

สองอย่างที่ตามมา:
1. **ตัวเลข capacity ใน paper 1 ไม่ต้องแก้** — ไม่ใช่ artifact จาก train/eval skew และไม่ต้อง errata
2. แรงที่ทำให้ recall ตกอยู่ที่ **retrieval/representation จริง** (key collision ใน `V`/`M`, การเขียนทับตอน consolidate, หรือ `G_rls` อิ่มตัว)
   ไม่ใช่สเกลของ `y_med` — สอดคล้องกับที่ toy แสดงว่า ridge สะสมได้ 24 ข้อ แต่ของจริง ~0.2 ข้อ/MiB

หมายเหตุ: ที่ strength .42 (K=32) แล้วยังไม่มีผลต่อ recall เพราะ recall เป็น 0 อยู่แล้ว — การทดสอบนี้จึงไวพอ
เฉพาะช่วงที่ยังมีสัญญาณให้กู้ (K=8) ซึ่งก็ไม่ขยับเช่นกัน

## การทดลองที่แยกได้ (eval-only, ไม่ต้องเทรน)

`strength_probe.py` รัน sweep เดียวกัน 2 รอบบน ckpt เดียว:
- `base` = ที่ paper วัด (strength ลด)
- `fix` = บังคับ strength = 1.0 หลังทุก `forget()` (แยกเฉพาะปัจจัยนี้ ไม่แตะ S/G_rls)

ถ้า recall ที่ K=16/32 ฟื้น → ตัวเลข capacity ใน paper 1 ต้องวัดใหม่ และนี่คือผลลัพธ์หลักของ paper 2
(**ผลจริง: ไม่ฟื้น — ดู "ผลจริง" ด้านล่าง**)

## ข้อควรระวัง

- ยังไม่ได้พิสูจน์ว่าเป็นสาเหตุ — correlate อย่างเดียวไม่พอ (`strength_probe.py` คือการพิสูจน์)
- ถ้าจะแก้ที่ตัวโมเดลควรแก้ที่ `consolidate` (รีเฟรช strength ของ expert ที่เพิ่งเขียน = "ทบทวนแล้วจำได้") ไม่ใช่ปิด decay ทั้งหมด เพราะ decay เป็นกลไกที่ paper 1 อ้างไว้

## แก้สคริปต์ก่อนรันจริง (2026-12-06, จากผลตรวจ 3 จุด)

1. **Env ของ v30g ต้องมาก่อน import** — `T.load_resized` ใช้ `load_state_dict(..., strict=False)` (train_v4.py:1449) ถ้าไม่ตั้ง flag
   โมดูล `SEM_WRITE` / `SEM_RLS` / `MEM_ABSTAIN` จะถูกทิ้งเงียบๆ ตอนนี้สคริปต์ตั้ง `os.environ.setdefault` เป็นชุด `V30G_ENV`
   *ก่อน* import `train_v4`/`Model` แล้ว และ assert `rls / sem=='pool' / abstain=='carbon' / conf_feat=='bounded' / G_rls-G_fam` หลังโหลด
   (ทดสอบแล้วบน base Qwen ใน cache: `sem='pool' rls=True abstain='carbon' conf_feat='bounded' peers=2 extra=[12,22]`)
2. **`max_new_tokens=40`** เท่ากับ `length_sweep_mem.py` (เดิม 24 ตัดคำตอบ RESTATE กลางประโยค) → คอลัมน์ `base` เทียบ `mem_v30g.json` ได้ตรง
3. **วัด `never_refuse` / `told_refuse` / `recall_oldest` / `recall_newest`** ในลูปเดียวกับ recall (คีย์ผลตรงกับ `mem_v30g.json`)
   สมมติฐานที่ต้องเช็ก: ที่ K=16/32 โมเดลไม่ได้ "ไม่มั่นใจจนปฏิเสธ" แต่ **เลิกปฏิเสธแล้วเดามั่ว** (never_refuse .042/.083)
   เพราะ `G_rls` อิ่มตัวดัน c3 ให้ p_found ค้างสูง ขณะที่ `y_med` ถูก strength กดจนฝ่อ → `hit = out_norm(y_fast + y_med)` เหลือแต่ y_fast
   ถ้า fix กู้ทั้ง recall และ never_refuse ขึ้นพร้อมกัน = หลักฐานว่ากลไกเดียวกัน

รัน (ไม่ต้อง export env แล้ว): `python3 "work by deepseek 4.1 flash/strength_probe.py" <ckpt> v9big out.json 8,16,32`
(`PROBE_MAXNEW`, `PROBE_COND=base|fix` ใช้ปรับได้) — สคริปต์จะเตือนเองถ้า `forget()` ไม่ถูกเรียกหรือ base strength ยังเป็น 1.0

หมายเหตุเครื่อง Mac นี้: การสร้าง wrapper (โหลด Qwen ผ่าน transformers) ทำให้ process abort ตอน teardown (exit 134, numpy 2.2 vs
numexpr/bottleneck ที่ build กับ numpy 1.x) — เกิด *หลัง* เขียน json ครบแล้ว ไม่กระทบผล แต่ exit code จะไม่เป็น 0
