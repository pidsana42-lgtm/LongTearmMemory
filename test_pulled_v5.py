"""Local smoke test of the v5 checkpoint pulled from HF (MPS/CPU)."""
import time, torch
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from train_nested import variant_options

t0 = time.time()
cfg = ProjectConfig(dtype=torch.bfloat16, **variant_options("v5_l10"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
sd = torch.load("pulled_v5/unified_nested_L18_v5_l10_blank.pt", map_location=cfg.device)
missing, unexpected = w.model.load_state_dict(sd, strict=False)
print(f"device={cfg.device} load {time.time()-t0:.0f}s missing={len(missing)} unexpected={len(unexpected)}", flush=True)

FACTS = ["สวัสดีครับ ผมชื่อกันตภณ ทำงานเป็นนักบิน",
         "หมาที่บ้านผมชื่อเจ้าลูกชิ้น",
         "รหัสล็อกเกอร์ของผมคือ 4729"]
Q_MEM = [("ผมชื่ออะไรครับ", "กันตภณ"), ("ผมทำอาชีพอะไร", "นักบิน"),
         ("หมาที่บ้านผมชื่ออะไร", "ลูกชิ้น"), ("รหัสล็อกเกอร์ของผมคืออะไร", "4729"),
         ("ผมชอบกินผลไม้อะไร", None)]  # never told
Q_GEN = [("เมืองหลวงของญี่ปุ่นคือเมืองอะไร", "โตเกียว"), ("คำว่าแมวในภาษาอังกฤษคืออะไร", "cat"),
         ("น้ำเดือดที่อุณหภูมิกี่องศาเซลเซียส", "100"), ("วันนี้เหนื่อยจัง แนะนำวิธีพักผ่อนหน่อย", None)]
VALUES = ["กันตภณ", "นักบิน", "ลูกชิ้น", "4729"]

def ask(q):
    return w.generate(q, max_new_tokens=48, update_memory=False).strip().replace("\n", " ")

def show(tag, q, key, a):
    if key is None:
        mark = "never-told" if tag == "MEM" else "chat"
        leak = [v for v in VALUES if v in a]
        print(f"  [{mark}{' LEAK '+str(leak) if leak else ''}] {q}\n     -> {a}")
    else:
        print(f"  [{'OK ' if key.lower() in a.lower() else 'XX '}] {q}\n     -> {a}")

w.memory.reset_memory()
for f in FACTS:
    w.memorize_text(f)
w.end_session(); w.memory.forget(days=1)

print("\n=== 1) ถามความจำทันที (วันถัดไป) ===")
for q, k in Q_MEM: show("MEM", q, k, ask(q))
print("\n=== 2) คุยเรื่องอื่น (ความจำยังโหลดอยู่) ===")
for q, k in Q_GEN: show("GEN", q, k, ask(q))
print("\n=== 3) ย้อนกลับมาถามความจำ ===")
for q, k in Q_MEM[:4]: show("MEM", q, k, ask(q))
w.memory.forget(days=7)
print("\n=== 4) ผ่านไปอีก 7 วัน ===")
for q, k in Q_MEM[:4]: show("MEM", q, k, ask(q))
w.memory.reset_memory()
print("\n=== 5) ล้างความจำแล้วถาม (ควรตอบไม่ได้) ===")
for q, k in Q_MEM[:4]: show("MEM", q, k, ask(q))
print(f"\ntotal {time.time()-t0:.0f}s")
