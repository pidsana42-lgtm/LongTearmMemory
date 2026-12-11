# D1 — ทำไม v2b พังที่ K=16 (และทำไม never_refuse เหลือ 4–8%)

ผู้วิเคราะห์: DeepSeek 4.1 Flash · 2026-12-07 · โฟลเดอร์ `work by deepseek 4.1 flash/d1_k16_diagnosis/`
ต้นทางผล: `ops/kaggle_out_v2_slots/v2_final/gate_evals/gate_v2b_best.json` (และ v2a)
ต้นทาง probe: `probe_pf_slots.py` → `probe_pf_slots.json` / `probe_pf_slots.log`

> ขอบเขต: ไม่แก้ไฟล์ root (`Model/*`, `train_v4.py`, `config.py`, `paper/*`) และไม่แตะ PID 5529 หรือ Modal job
> `ltm-v2c-resume`; ไม่มีการเทรนใหม่. probe เป็น forward-only (ไม่ generate) บน ckpt
> `ops/kaggle_out_v2_slots/v2_final/v2b/unified_nested_L18_v2b_blank.pt` ด้วย code path
> `ops/colab_v2c/work` (เส้นเดียวกับ Mac smoke test เดิม เพราะ root `Model/` ไม่มี SVD-slot ของ v2b)

---

## 0. สรุปผู้บริหาร (อ่านบรรทัดนี้ก่อน)

1. **ไม่ใช่ "ลืม fact เก่าเพราะถูกเขียนทับ"** — ที่ K=8 fact เก่าสุด (tertile แรก) recall **.256** ดีกว่า
   กลาง **.179**; ที่ K=16 ทุกช่วงอายุพังพร้อมกัน (first .000 / mid .091 / last .062) ไม่มี gradient ตามอายุ
2. **ไม่ใช่ capacity ของ slot** — ใช้จริง 714 → 1,202 → 1,864 จาก 8,192 ใบ (K=4/8/16) และ**โตแบบ sublinear**
   เพราะแต่ละ session เขียน slot ใหม่จริงแค่ 178 → 150 → **116** ใบ แต่ re-touch slot เดิม 40 → 68 → **105** ใบ
3. **สาเหตุหลักของ never_refuse 4–8%: feature ของ abstain head อิ่มตัวและแยก told/never ไม่ออก**
   — c5 (max slot cosine) = **.9887/.9922/.9887** เท่ากันเป๊ะทั้ง told และ never ทุก K
   — c3 (ridge familiarity) = .306→.360→.406 (told) กับ .304→.351→.399 (never) แทบเท่ากัน
   — p_found = .808/.822/.833 (told) กับ .798/.825/.833 (never) → head ตอบ "เจอ" เหมือนกันหมด
4. **สาเหตุหลักของ recall .222 → .042: slot ถูกใช้ซ้ำข้าม session จนค่าใน slot เป็นส่วนผสม +
   episode ยาวเกินช่วงเทรน 2–3 เท่า** — ที่ K=16 read slot ถูกเขียนโดยเฉลี่ย **3.54 session** (never = 4.0),
   read มาจาก slot ของ session อื่น **71.9%**, multi-session slot 785/1,864 (42%)
5. **y_fast ไม่ได้กลบ y_med** — สัดส่วน ||y_med||/||y_fast|| **โต**ตาม K: .197 → .293 → **.491**
   (ตรงข้ามกับสมมติฐาน "y_med ฝ่อ")
6. **train/eval length skew เป็นตัวเร่งที่ชัดเจน** — เทรนด้วย `LONG_EP_MAX=32` fact แต่ K=16 คือ
   **67–90 fact (2.1–2.8×)**; ใน log เทรนมี `OOM skip episode` 16 ครั้งใน 160 step ซึ่งน่าจะกิน
   episode ยาวที่สุดทิ้ง → ช่วงยาวยิ่งถูกเทรนน้อยลง (ต้องเช็ค ratio จริงก่อนสรุป)

---

## 1. วิเคราะห์จาก gate JSON (ไม่โหลดโมเดล)

### 1.1 ตารางหลักตาม K (v2b, 6 episode, 72 told / 24 never ที่ K=4–16)

| K | mean facts | recall | told_refuse | never_refuse | recall_oldest (pos0) | n pos0 |
|---|---|---|---|---|---|---|
| 1 | 4.2 | .280 | .240 | .417 | .280 | 25 |
| 2 | 8.6 | .412 | .078 | .208 | .333 | 24 |
| 4 | 17.7 | .333 | .042 | .167 | .500 | 26 |
| 8 | 35.7 | .222 | .069 | **.042** (1/24) | .400 | 15 |
| 16 | 74.7 | **.042** (3/72) | .000 | **.083** (2/24) | .000 | 7 |
| 32 | 150.7 | .056 | .000 | .000 | .000 | 3 |

### 1.2 แยกตามอายุ fact (tertile ของ session index; 0 = บอกแรกสุด)

| K | first (เก่า) | mid | last (ใหม่) |
|---|---|---|---|
| 4 | n=55 rec **.400** | n=17 rec .118 | n=0 |
| 8 | n=43 rec **.256** | n=28 rec .179 | n=1 rec .000 |
| 16 | n=34 rec **.000** | n=22 rec .091 | n=16 rec .062 |
| 32 | n=15 rec .000 | n=13 rec .154 | n=8 rec .000 |

**ข้อสรุป: ไม่มี "old facts ถูกลบ" gradient.** ที่ K=8 ของเก่ากลับดีกว่า; ที่ K=16 พังทั้ง episode พร้อมกัน
(ทุก episode: e0 .083, e1 0, e2 0, e3 0, e4 .083, e5 .083) → เป็น failure ระดับ **global/distribution** ไม่ใช่
การเขียนทับเฉพาะ session แรก

### 1.3 per-episode ที่ K=16 (ไม่มี episode ไหนรอด)

| e | facts | lang | recall | told_refuse | never_refuse |
|---|---|---|---|---|---|
| 0 | 67 | en | .083 | 0 | 0 |
| 1 | 76 | th | .000 | 0 | 0 |
| 2 | 69 | en | .000 | 0 | 0 |
| 3 | 90 | th | .000 | 0 | .25 |
| 4 | 67 | en | .083 | 0 | 0 |
| 5 | 79 | th | .083 | 0 | .25 |

### 1.4 failure mode ของข้อที่ตอบผิด (v2b)

| K | ผิดทั้งหมด | wrong/invented | cross_fact (หยิบ fact อื่นใน episode) | refused |
|---|---|---|---|---|
| 8 | 56 | **46** | 5 | 5 |
| 16 | 69 | **69** | 1 | **0** |

never-told ที่ K=8: refused 1/24, invented 20, leak fact ที่บอกแล้ว 3
never-told ที่ K=16: refused 2/24, invented 22, leak 0

ตัวอย่างคำตอบผิดที่ชี้ว่า **ค่าใน slot ถูกกลืน/ขาด** มากกว่าหยิบผิดข้อ:
`"your fiddle leaf fig is named bps."` / `"your monstera is named bps."` (ค่าเดียวกันกับคนละ fact),
`"your swim coach is dr."` (ตัดกลางค่า `Priya Nair`), `"you bought the dolly"` (ค่า `dell u2723qe`),
`"your dog's name is bary"` (ค่า `Biscuit`).

> หมายเหตุ: การนับ "invented" รวมคำตอบที่ค่าเพี้ยน/ตัดกลางค่า ไม่ได้แปลว่าประดิษฐ์ใหม่ทั้งหมด

---

## 2. Probe บน ckpt v2b (forward-only, 2 episode × K=4/8/16)

### 2.1 ความถูกต้องของ probe (reproduce gate ได้)

| K | gate recall (e0,e1) | probe hit | หมายเหตุ |
|---|---|---|---|
| 4 | .42 / .17 → .29 | 7/24 = **.292** | ตรง |
| 8 | .33 / .25 → .29 | 7/24 = **.292** | ตรง |
| 16 | .083 / 0 → .042 | 1/24 = **.042** | ตรง |

(ใช้ `ops/localrun/dataset/multifact_test.jsonl` 233 บรรทัด md5 `8d28c5…` = `data_md5` ของ gate)

### 2.2 p_found / c3 / c5 / y-norm (told vs never)

| K | p_found told | p_found never | c3 told | c3 never | c5 told | c5 never | c5>τ | ‖y_med‖/‖y_fast‖ |
|---|---|---|---|---|---|---|---|---|
| 4 | .808 | .798 | .306 | .304 | .9887 | .9887 | 100% | .197 |
| 8 | .822 | .825 | .360 | .351 | .9922 | .9922 | 100% | .293 |
| 16 | .833 | .833 | .406 | .399 | .9887 | .9887 | 100% | **.491** |

Feature ทั้ง 6 ตัว (mean; เรียง c1..c6 ตาม `_feats`):

| K | c1 ‖y_fast‖ | c2 read norm | c3 familiarity | c4 Gram frac | c5 slot cos | c6 log‖y_med‖ |
|---|---|---|---|---|---|---|
| 4 told | .760 | .122 | .306 | .020 | .989 | .515 |
| 4 never | .761 | .123 | .304 | .020 | .989 | .545 |
| 8 told | .764 | .080 | .360 | .019 | .992 | .536 |
| 8 never | .765 | .081 | .351 | .019 | .992 | .602 |
| 16 told | .774 | .060 | .406 | .019 | .989 | .658 |
| 16 never | .771 | .060 | .399 | .019 | .989 | .629 |

**ข้อค้นพบสำคัญ: c3 กับ c5 แทบไม่ต่างระหว่าง told/never และ c5 ชนเพดาน ~0.99 ทุก query.**
p_found จึงถูกขับด้วย feature ที่ไม่มีข้อมูล "มี/ไม่มี" เลย; ค่าที่เพิ่มตาม K (c3 .30→.41, c6 .52→.66)
ดัน p_found ขึ้นทั้งสองฝั่ง → never ถูกตอบว่า "เจอ" มากขึ้นเรื่อย ๆ.

### 2.3 การเขียน/อ่าน slot (overlap ข้าม session)

| K | unique slots | touched/session | **new vs prior**/session | **re-touch**/session | slots ที่ถูกเขียน ≥2 session | read slot = session ถูก | read slot = session อื่น | owners/read (told) | owners/read (never) |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 714 | 218.1 | **178.5** | 39.6 | 129 (18%) | .365 | .635 | 1.25 | 1.59 |
| 8 | 1,202 | 217.8 | **150.3** | 67.5 | 357 (30%) | .292 | .708 | 1.99 | 2.34 |
| 16 | 1,864 | 221.5 | **116.5** | **105.0** | **785 (42%)** | **.281** | **.719** | **3.54** | **4.00** |

- `new vs prior` = slot ที่ V เปลี่ยนและยังไม่เคยถูกแตะใน session ก่อนหน้า; `re-touch` = ถูกแตะแล้ว
- `owners/read` = จำนวน session ที่เคยเขียน slot ที่ถูกอ่าน (เฉลี่ยต่อ read slot 1 ใบ)
- never-told: **100%** ของ read slot ถูกเขียนโดยอย่างน้อย 1 session และที่ K=16 เฉลี่ยถูกเขียนโดย 4 session

**อ่านว่า:** slot ไม่ได้เต็ม แต่ "ที่อยู่" ไม่แยก session — ยิ่ง K มาก slot ที่อ่านยิ่งเป็นของที่ถูกเขียนหลายรอบ
ค่าในนั้นจึงเป็นค่าเฉลี่ยถ่วงน้ำหนักของหลาย session (สอดคล้องกับคำตอบเพี้ยน/ค่าเดียวกันหลาย fact).

### 2.4 hit vs miss (join กับ gate จริง)

| K | hits | p_found hit/miss | c5 hit/miss | ‖y_med‖/‖y_fast‖ hit/miss |
|---|---|---|---|---|---|
| 4 | 7 | .809 / .808 | .990 / .988 | .234 / .183 |
| 8 | 7 | .826 / .820 | .992 / .992 | **.379 / .258** |
| 16 | 1 | .861 / .832 | .985 / .989 | **.838 / .476** |

p_found/c5 แยก hit/miss **ไม่ได้เลย**; สัญญาณเดียวที่พอแยกได้คือขนาดสัมพัทธ์ของ y_med (แต่ n น้อยที่ K=16)

---

## 3. ตอบคำถามตรง ๆ

### 3.1 ทำไม never_refuse เหลือ 4–8% ที่ K=8/16

เพราะ abstain head ไม่มี feature ที่บอก "ไม่มีในความจำ" อีกแล้ว:

- `c5 = max cosine ระหว่าง query กับ slot key ที่เขียนแล้ว` ชนเพดาน **~0.99** ทุก query (ทั้ง told/never)
  — max ของ key ~1,800 ใบทำให้ค่า extreme-value อิ่มตัว; threshold `SLOT_TAU=.25` จึงไร้ความหมาย (ผ่าน 100%)
- `c3 = ridge familiarity` **โตตามจำนวน token ที่สะสม** (.306→.406) และเท่ากันทั้ง told/never
  เพราะมันวัดว่า "query อยู่ใน span ของสิ่งที่เคยเขียน" ซึ่งจริงสำหรับทุกคำถามเมื่อเขียนเยอะ
- p_found จึง ~.80–.83 ทั้งสองฝั่ง; ที่ฝึกมาก็แยกได้น้อย (log: `pf_told .645` vs `pf_never .427` step150)
  และที่ eval สูงขึ้นทั้งคู่ (.83/.83) → ยิ่งไม่ปฏิเสธ

### 3.2 ทำไม recall .222 (K=8) → .042 (K=16) ทั้งที่ใช้ 1,866/8,192 slot

1. **Slot ถูกใช้ซ้ำ ไม่ใช่เต็ม**: session ใหม่เขียน slot ใหม่จริงแค่ 116 ใบ และ re-touch ของเก่า 105 ใบ
   (K=8: 150/68). slot ที่ถูกเขียน ≥2 session มี 42% และ read slot ที่ K=16 ถูกเขียนโดยเฉลี่ย 3.54 session
   → ค่าใน slot เป็นการเฉลี่ยข้าม session (LS consolidation แตะ ~220 slot/session, mean|dV| ~18)
2. **Addressing ไม่แยก session**: 71.9% ของ top-2 read มาจาก slot ของ session อื่น (K=8: 70.8%) และ
   c5/c3 อิ่มตัวจนอ่านแบบ "sharp" ไม่ได้
3. **Episode ยาวเกินช่วงเทรน 2–3 เท่า**: `LONG_EP_MAX=32` fact แต่ K=16 = 67–90 fact / 16 session
   (~7–8 session คือเพดานเทรน) + `OOM skip episode` 16 ครั้ง ทำให้ช่วงยาวถูกเทรนน้อยลงอีก
   → failure เกิดพร้อมกันทุก session (ข้อ 1.2) ไม่ใช่เฉพาะ fact เก่า
4. **ไม่ใช่ y_med ฝ่อ**: ‖y_med‖/‖y_fast‖ โต .197→.491; y_med มีขนาด แต่เนื้อหาของผสม
5. **ไม่ใช่ slot ไม่ทำงาน**: `m_zero` K8 = .139 (เทียบ v30g .014) แปลว่า slot path ดีขึ้น 10× แต่
   recall ที่เหลือยังถูกจำกัดด้วยคุณภาพการเขียน/ที่อยู่ข้างบน

---

## 4. ข้อเสนอสำหรับ v2.1 (ตัวเลข/knob ที่ควรปรับ)

> ห้ามรันเทรนใหม่เองตามคำสั่ง; รอผล v2c บน Modal ก่อนแล้วค่อยเลือกชุดนี้. ทุกข้อเป็น "แก้ทีละกลุ่ม" เพื่อวัดผลได้

### 4.1 กลุ่ม A — ปิด length skew (leverage สูงสุด, ทำก่อน)

| knob | ค่า v2b | เสนอ v2.1 | เหตุผล |
|---|---|---|---|
| `LONG_EP_MAX` | 32 | **96–128** | K=16 = 67–90 fact, K=32 = 150; ต้องเห็นช่วงนี้ตอนเทรน |
| `LONG_EP_MIN` | 8 | **16** | ลดสัดส่วน episode สั้นที่ไม่ได้ฝึก capacity |
| `QA_MAX_ITEMS` | 6 | **12** (เมื่อ fact > 64) | ฝึกถามหลายข้อใน episode ยาว ไม่ใช่เขียนแล้วไม่ฝึกอ่าน |
| `MEM_CKPT` | 16 | **8** หรือ retry ที่ 3/4 ความยาว | log มี `OOM skip episode` 16 ครั้งใน 160 step — ต้องกันไม่ให้ episode ยาวถูก skip |
| CHECK buckets | mf_1…mf_6_8 | เพิ่ม **mf_9_16 / mf_17_32 / mf_33+** | ตอนนี้ไม่มี eval ยาวเลย จึงมองไม่เห็น collapse ก่อน gate |

เป้าหมาย: ให้ K=16 อยู่ใน training distribution ก่อนปรับอย่างอื่น

### 4.2 กลุ่ม B — ทำให้ abstain head แยก "มี/ไม่มี" ได้

| knob / งาน | เสนอ | เหตุผลจากตัวเลข |
|---|---|---|
| c5 feature | เปลี่ยนจาก `max cos` เป็น **top-k mean** หรือ **margin เหนือ slot ที่ดีที่สุดต่าง session** | c5=.9887/.9922 เท่ากัน told/never, ชนเพดาน |
| c3 feature | เพิ่ม normalization ของ c3 เอง (เช่น หาร `qGq` ด้วย `Σ diag(G)` หรือเทียบกับ null baseline) — `CONF_NINV=1` ช่วยแค่ c2/c4 ไม่แตะ c3 | c3 .306→.406 ตาม K และเท่ากัน told/never |
| p_found loss | เพิ่ม **pairwise margin** `p_found(told) − p_found(never) ≥ m` บน episode ยาว | training pf .645/.427 แต่ eval .833/.833 = skew |
| `conf_x` dropout | ทดสอบ `CONF_X_OFF=1` หรือ scale ตอน eval ให้ตรง train (dropout p=.3) | train มี dropout, eval ไม่มี → logit บวมที่ eval |
| eval | รายงาน `pf_never` และ never_refuse บน **K=8/16** ระหว่างเทรน | ตอนนี้เห็นแค่ short bucket |

### 4.3 กลุ่ม C — ลดการเขียนทับ/ผสมค่าใน slot

| knob | ค่า v2b | เสนอ | เหตุผล |
|---|---|---|---|
| `SLOT_LS_LAM` | 0.15 | **0.5** (sweep 0.3/0.5/1.0) | LS แตะ ~220 slot/session และ mean\|dV\| ~18 |
| active set ของ `_consolidate_ls` | ทุก slot ที่ A≠0 | จำกัดที่ **union ของ top-k ของ cue ใน session** | ปัจจุบัน dV กระจายข้าม session |
| session addressing | — | เพิ่ม **session-scoped salt/key** (หรือ `SLOT_CONV` ข้าม session) | read 71.9% เป็น slot ของ session อื่น |
| `SLOT_VAL_DIM` | 256 | **384–512** | บีบค่า 1024→256 (4×) เสี่ยงต่อค่าเพี้ยน/ตัดกลางคำ |
| slot budget | — | ทดลอง **exclusive slots ต่อ session** ที่ K≥8 | new/session ตกลง 178→116, re-touch 40→105 |

### 4.4 กลุ่ม D — วัดเพิ่มก่อนตัดสิน (eval-only, ไม่เทรน)

1. เพิ่ม `m_zero` ที่ **K=16** (ตอนนี้มีแค่ K=8=.139) เพื่อแยกว่าพังที่ M หรือ slot
2. เพิ่ม gate metric **read-slot session-ownership** (คำนวณแบบ probe นี้ได้ถูกและเร็ว) — วัด addressing โดยตรง
3. วัด **value reconstruction** ของ `slot_val_down/up` หลังเทรน (ไม่ใช่ step0) เพื่อดูว่าระดับบีบอัด 256 พอหรือไม่
4. ถ้าจะทดลอง v2c (flat 8,192, ไม่มี router) ให้ดูว่า c5 ยังชน 0.99 ไหม — ถ้ายัง แปลว่าปัญหาอยู่ที่ feature/address ไม่ใช่ router

### 4.5 สิ่งที่ **ไม่** ควรทำ (ผลชี้ว่าไม่ใช่สาเหตุ)

- ไม่ต้องเพิ่มจำนวน slot (8,192 ใช้ไป 1,864 และโต sublinear)
- ไม่ต้องเพิ่ม strength decay fix / คืน `expert_strength` (v2b มี `STRENGTH_REFRESH=1` อยู่แล้ว)
- ไม่ต้องแก้ y_med scale (y_med โตตาม K ไม่ได้ฝ่อ)

---

## 5. ข้อจำกัด

- probe เป็น **forward-only** ไม่ได้ generate; "hit" ถูก join จาก gate row ของ episode เดียวกัน (e=0,1)
  ซึ่ง reproduce ได้ตรง (K8 .292 vs gate .29, K16 .042 vs .042)
- probe ใช้ 2 episode/K (คำสั่งอนุญาต 2–3) — ตัวเลข write/read เป็นค่าเฉลี่ยของ 2 episode
- c5/c3 อ่านจาก `_feats` ที่เป็น **cummax ตาม token** (ค่าที่ abstain head เห็นจริง) ไม่ใช่ per-token ดิบ
- การตีความ "ค่าใน slot เป็นส่วนผสม" มาจาก overlap/ownership + ตัวอย่างคำตอบ ไม่ได้ decode ค่าออกมาตรง ๆ
- ตัวเลข gate ทั้งหมดเป็นของ v2b ตามคำสั่ง; v2a ใช้ประกอบเฉพาะตาราง failure mode (ให้ภาพเดียวกัน คือ K=16
  พังพร้อมกันทุก session) แต่ตัวเลข capacity/abstain ในรายงานนี้เป็นของ v2b เท่านั้น

---

## 6. ไฟล์ที่ผลิต

| ไฟล์ | เนื้อหา |
|---|---|
| `probe_pf_slots.py` | สคริปต์ probe (forward-only, flush + `os._exit(0)`) |
| `probe_pf_slots.json` | ผลดิบ: summary, write_rows, rows (ทุกคำถาม) |
| `probe_pf_slots.log` | log การรัน + PROBE_SUMMARY |
| `DIAGNOSIS_TH.md` | เอกสารนี้ |

รันซ้ำ: `python3 "work by deepseek 4.1 flash/d1_k16_diagnosis/probe_pf_slots.py"`
(ปรับ `PROBE_KS`, `PROBE_N_EPS` ผ่าน env ได้)
