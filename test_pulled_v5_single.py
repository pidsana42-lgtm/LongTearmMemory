import time, torch
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from train_nested import variant_options
cfg = ProjectConfig(dtype=(torch.float32 if __import__("os").environ.get("FP32") else torch.bfloat16), **variant_options("v5_l10"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
w.model.load_state_dict(torch.load("pulled_v5/unified_nested_L18_v5_l10_blank.pt", map_location=cfg.device), strict=False)
ask = lambda q: w.generate(q, max_new_tokens=40, update_memory=False).strip().replace("\n", " ")
CASES = [("หมาที่บ้านผมชื่อเจ้าลูกชิ้น", "หมาที่บ้านผมชื่ออะไร", "ลูกชิ้น"),
         ("ผมทำงานเป็นนักบินครับ", "ผมทำอาชีพอะไร", "นักบิน"),
         ("รหัสล็อกเกอร์ของผมคือ 4729", "รหัสล็อกเกอร์ของผมคืออะไร", "4729"),
         ("ผมชอบกินทุเรียนมากที่สุด", "ผลไม้ที่ผมชอบที่สุดคืออะไร", "ทุเรียน"),
         ("แฟนผมชื่อพิมพ์ลดา", "แฟนผมชื่ออะไร", "พิมพ์ลดา"),
         ("ผมเกิดที่จังหวัดเชียงราย", "ผมเกิดที่จังหวัดอะไร", "เชียงราย")]
OTHER = ["เมืองหลวงของญี่ปุ่นคือเมืองอะไร", "วันนี้อากาศร้อนจัง", "คำว่าแมวในภาษาอังกฤษคืออะไร"]
ok_now = ok_back = ok_wiped = 0
for tell, q, v in CASES:
    w.memory.reset_memory(); w.memorize_text(tell); w.end_session(); w.memory.forget(days=1)
    a1 = ask(q)
    others = [ask(o) for o in OTHER]
    a2 = ask(q)
    w.memory.reset_memory(); a0 = ask(q)
    ok_now += v in a1; ok_back += v in a2; ok_wiped += v in a0
    print(f"\nบอก: {tell}\n  ถามทันที  [{'OK' if v in a1 else 'XX'}] {a1[:90]}")
    for o, a in zip(OTHER, others):
        print(f"  คุยอื่น{' LEAK' if v in a else ''}: {o} -> {a[:70]}")
    print(f"  ย้อนกลับ  [{'OK' if v in a2 else 'XX'}] {a2[:90]}\n  ล้างจำ    [{'OK' if v in a0 else '--'}] {a0[:60]}")
n = len(CASES); print(f"\nสรุป: ถามทันที {ok_now}/{n}  ย้อนกลับ {ok_back}/{n}  ล้างความจำ {ok_wiped}/{n}")
