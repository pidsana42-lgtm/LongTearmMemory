# วิธีเสียบ `v11_keyfix` เข้า `config.py`, `Model/`, `train_nested.py` และ `train_v4.py`

> **สถานะ:** เอกสารคู่มือ diff เท่านั้น (ยังไม่ได้แก้ไฟล์หลักใดๆ ตามกติกา)
> โค้ดพร้อมใช้งานและผ่านเทสต์บน CPU อยู่ที่ `agy_lab/v11_keyfix/keyfix_patch.py`

---

## 1. สรุปหลักการทำงานสั้นๆ
- เมื่อ `mem_key_center: bool = False` (ค่าเริ่มต้น): โมดูลไม่สร้าง buffer เพิ่ม ไม่แตะ `_grad_state` (ยังคงเป็น 5-tuple เดิม) และส่งผลลัพธ์ตรงกันทุกบิต 100% กับ `NestedMemoryLayer` เดิม
- เมื่อ `mem_key_center: bool = True`:
  - เก็บ state ขนาดคงที่ **`O(d_mem)`** (ไม่โตตามจำนวนข้อความ/เซสชัน):
    - `k_mean`: `(d_mem,)`, `k_count`: `(1,)`
    - `q_mean`: `(d_mem,)`, `q_count`: `(1,)`
  - ลบค่าเฉลี่ยสะสม **เฉพาะ token ก่อนหน้า (`0 .. t-1`)** ออกก่อนทำ `F.normalize` ทั้งฝั่งเขียน (`Wk`) และฝั่งอ่าน (`Wq`)
  - ที่ token แรกสุดของ episode (`count == 0`) ใช้ `mu_0 = 0` เพื่อไม่ให้เกิด `u_0 - u_0 = 0`
  - ตอนรัน `generate()` แบบ KV-cache ทีละ 1 token (`T = 1`) ค่า `q_mean` และ `q_count` จากช่วง prefill ถูกส่งต่ออัตโนมัติ ทำให้ผลลัพธ์ตอน decode ทีละ token ตรงกับตอนเทรนแบบ teacher-forcing ทุกประการ
  - รองรับตัวเลือกเสริมหากผลจากงาน 2 (Key-Fix Probe) ชี้ว่าแบบอื่นดีกว่า:
    - `mem_key_center_mode`: `"base"` (ค่าเริ่มต้น, ขนาด `d_mem`) | `"base_poly"` (`d_mem + poly_dim`) | `"feat"` (`d_key`)
    - `mem_key_center_ema`: `0.0` (ค่าเฉลี่ยสะสมแม่นยำ `1/t`) หรือเช่น `0.9` (EMA ปรับตัวไวเมื่อสลับภาษาระหว่างเซสชัน)

---

## 2. จุดที่ต้องแก้เมื่อพร้อมรวมเข้าโค้ดหลัก (4 ไฟล์, รวม ~20 บรรทัด)

### 2.1 `config.py` — เพิ่ม flag ใน `ProjectConfig` (ค่าเริ่ม = ปิด)
```diff
--- a/config.py
+++ b/config.py
@@ -47,4 +47,7 @@ class ProjectConfig:
     mem_update_rule: str = "atlas" # "atlas" (Muon delta rule) or "gdn2" (Gated DeltaNet-2 decoupled erase/write)
     mem_heads: int = 1             # v9: multi-head M (block-diagonal heads, per-head key normalisation)
     mem_extra_layers: tuple = ()   # v5: additional memory layers injected after these decoder layers
     think_recall: bool = False     # v5c_think: answer = <think>\n{what the user told me}\n</think>\n\n{answer}
+    mem_key_center: bool = False   # v11: causal episode running-mean centering before key/query normalisation
+    mem_key_center_mode: str = "base"  # "base" (d_mem) | "base_poly" (d_mem + poly_dim) | "feat" (d_key)
+    mem_key_center_ema: float = 0.0    # 0.0 = exact cumulative prior mean; (0,1) = causal EMA
```

### 2.2 `Model/qwen_memory.py` — ส่ง flag เข้า `KeyCenteredNestedMemoryLayer` (หรือรวมเข้า `NestedMemoryLayer`)
หากเสียบแบบไม่แตะ `Model/nested_memory.py` สามารถเปลี่ยนเฉพาะ constructor ใน `Model/qwen_memory.py` (หรือย้ายเมธอดจาก `keyfix_patch.py` เข้า `NestedMemoryLayer` โดยตรงก็ได้):
```diff
--- a/Model/qwen_memory.py
+++ b/Model/qwen_memory.py
@@ -13,7 +13,7 @@ from config import ProjectConfig
 from .gated_memory import GatedSlotMemory
 from .life_memory_moe import LifeMemoryMoE
-from .nested_memory import NestedMemoryLayer
+from agy_lab.v11_keyfix.keyfix_patch import KeyCenteredNestedMemoryLayer as NestedMemoryLayer
 from .titans_memory import NeuralMemoryLayer
@@ -100,6 +100,9 @@ class QwenMemoryWrapper:
                 mem_untied=getattr(self.cfg, "mem_untied", False),
                 update_rule=getattr(self.cfg, "mem_update_rule", "atlas"),
                 mem_heads=getattr(self.cfg, "mem_heads", 1),
+                key_center=getattr(self.cfg, "mem_key_center", False),
+                key_center_mode=getattr(self.cfg, "mem_key_center_mode", "base"),
+                key_center_ema=getattr(self.cfg, "mem_key_center_ema", 0.0),
             )
@@ -123,6 +126,9 @@ class QwenMemoryWrapper:
                     mem_untied=getattr(self.cfg, "mem_untied", False),
                     update_rule=getattr(self.cfg, "mem_update_rule", "atlas"),
                     mem_heads=getattr(self.cfg, "mem_heads", 1),
+                    key_center=getattr(self.cfg, "mem_key_center", False),
+                    key_center_mode=getattr(self.cfg, "mem_key_center_mode", "base"),
+                    key_center_ema=getattr(self.cfg, "mem_key_center_ema", 0.0),
                 )
```

### 2.3 `train_nested.py` — เปิดใช้ใน `VARIANTS["v11"]` (หรือสร้าง `VARIANTS["v11_kc"]`)
```diff
--- a/train_nested.py
+++ b/train_nested.py
@@ -84,3 +84,4 @@ VARIANTS["v10x"] = {**VARIANTS["v5_l10"], "mem_d_mem": 128, "mem_loops": 4, "mem
 # EN-TH cosine L12 .70, L14 .77 peak, L18 .64, L22 .51). Only change vs v9big -> isolates the cross-language effect.
 VARIANTS["v11"] = {**VARIANTS["v5_l10"], "mem_d_mem": 512, "mem_extra_layers": (14, 22)}
+VARIANTS["v11_kc"] = {**VARIANTS["v11"], "mem_key_center": True, "mem_key_center_mode": "base"}
```

### 2.4 `train_v4.py` — จุดเดียวที่แกะ tuple `_grad_state` แบบฟิกซ์ 5 ตัว (`_fade`)
ใน `train_v4.py` บรรทัดอื่นๆ ทั้งหมด (`run_fusion` บรรทัด 432, `run_multi` บรรทัด 646 & 656, `recall_loss` บรรทัด 251–252, `load_resized` บรรทัด 787 `strict=False`) รองรับ `_grad_state` แบบ 9-tuple `(M, S, V, bx, bs, km, kc, qm, qc)` และ `mem._feat(x, query=True)` แบบ 2D อยู่แล้วโดยอัตโนมัติ **มีเพียงฟังก์ชัน `_fade` บรรทัด 630 จุดเดียว** ที่ unpack แบบฟิกซ์ 5 ตัว จึงแก้ด้วย `*rest` เพียง 2 บรรทัด:

```diff
--- a/train_v4.py
+++ b/train_v4.py
@@ -627,6 +627,6 @@ def _fade(w_or_mem, days: float) -> None:
     for mem in mems:
         if mem._grad_state is None:
             continue
-        M, S, V, bx, bs = mem._grad_state
-        mem.__dict__["_grad_state"] = (M * math.exp(-0.05 * days), S * 0.0, V, bx, bs)
+        M, S, V, *rest = mem._grad_state
+        mem.__dict__["_grad_state"] = (M * math.exp(-0.05 * days), S * 0.0, V, *rest)
```

*(หมายเหตุเสริมสำหรับ `recall_loss` บรรทัด 252 หากใช้กับโมเดลที่มี `mem_loops > 0` เช่น `v10x`: `mem._grad_state[0][0]` มีความกว้าง `d_state > d_key` ดังนั้นใช้ `mem._mem_read(M[None], mem._feat(x, query=True)[None])[0]` แทน `einsum` ตรงๆ จะรองรับทั้ง `v11` และ `v10x` พร้อมกัน)*
