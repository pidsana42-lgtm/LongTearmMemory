# ที่เก็บ checkpoint ทั้งหมด (กันลืม) — อัปเดต 2026-12-05

**ที่เก็บถาวร:** Hugging Face repo **`Jommarn/ltm-ckpts-public`** (PUBLIC, ผู้ใช้อนุมัติ 5 ธ.ค. เพราะ private เต็ม + เก็บบน volume แพง)
และ repo เก่า `Jommarn/ltm-ckpts` (private: v13a, v21a, v22a, v25q, v26a)

## โครงสร้างใน repo
| path ใน repo | มาจาก | คืออะไร |
|---|---|---|
| `v21a/…` | เดิม | base ของ paper |
| `v30e/v30f/v30g/v31a/v31b/v32a/` | Lightning studio | checkpoint ที่ใช้ใน paper (ชื่อใน paper: double/single/balanced twins, head retrain ×3 seed, head retrain + LoRA, capacity pilot) |
| `studio/runs/…` | Lightning studio | checkpoint อื่นทั้งหมดจาก studio (v30a, v30b, s50/s150 copies ฯลฯ) ตาม path เดิม |
| `archive/v3 … v27/` | เครื่อง Mac | ประวัติการพัฒนาทั้งหมด (v3, v5, v6, v8, v9big, v11, v13, v15, v16, v18, v19c, v20c2/m2, v27, Qwen-2B) |
| `MANIFEST.json` | Mac | ทุกไฟล์ใน archive: path เดิม, ขนาด, คำอธิบาย, env flags ที่ต้องใช้ตอนโหลด |
| `STUDIO_MANIFEST.json` | studio | ทุกไฟล์จาก studio: path เดิม, ขนาด |
| `README.md` | Mac | model card: วิธีโหลด, env flags, ตารางผล paper, lineage |

## วิธีโหลดกลับ
```
hf download Jommarn/ltm-ckpts-public v31b/v31b_s100.pt --local-dir ckpts/
```
แล้วใน Python: `ProjectConfig(**train_nested.variant_options("v9big"))` → `QwenMemoryWrapper` → `train_v4.load_resized(w, path)`
พร้อม env flags ตาราง README (เช่น v31a/v31b ต้อง `CONF_X_OFF=1`)

## สคริปต์
- Mac: `ops/hf_archive/push_local_and_clean.py` (อัป → ตรวจขนาด → ลบไฟล์ในเครื่อง ทีละไฟล์; log `ops/hf_archive/push_local.log`)
- Studio: `/teamspace/studios/this_studio/push_public_and_clean.py` (ต้นฉบับ `ops/logs/push_public_and_clean.py`)
- base model Qwen ในเครื่อง (`base_model/`) ลบแล้ว — โค้ดโหลดจาก hub `Qwen/Qwen3.5-0.8B` อยู่แล้ว

## กลับมาทำต่อ: เรียกไฟล์คืนไปที่ path เดิม
ไฟล์ทุกตัวใน `archive/` จำ path เดิมในเครื่องไว้ใน `MANIFEST.json` สคริปต์นี้โหลดกลับไปวางที่เดิมให้ โค้ดเก่าที่อ้าง path เดิม (เช่น `ops/ckpts/v18_s100_blank.pt`) จึงใช้ต่อได้ทันที
```
python3 ops/hf_archive/restore.py              # ดูรายการทั้งหมด
python3 ops/hf_archive/restore.py v18 v19c     # เรียกคืนเฉพาะไฟล์ที่ชื่อมีคำนี้
python3 ops/hf_archive/restore.py --all        # คืนทั้งหมด (~45 GB เช็คที่ว่างก่อน)
```
checkpoint ชุด paper (จาก studio) ใช้: `hf download Jommarn/ltm-ckpts-public v31b/v31b_s100.pt --local-dir ops/ckpts`
