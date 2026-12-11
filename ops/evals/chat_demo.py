"""Manual chat demo: tell natural messages (TH+EN), then ask. Run from ops/localrun:
USE_MPS=1 python ~/LongTearmMemory/ops/evals/chat_demo.py <ckpt> <variant> <out.json>"""
import json, os, sys, time
sys.path.insert(0, os.getcwd())
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
ckpt, variant, out = sys.argv[1], sys.argv[2], sys.argv[3]
dev = "mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
ask = lambda q: w.generate(q, max_new_tokens=60, update_memory=False).strip()
SCEN = [
 {"name": "TH 3 เรื่อง", "msgs": [
   "สวัสดีครับ ผมชื่อต้น ตอนนี้ทำงานเป็นวิศวกรอยู่ที่ขอนแก่น",
   "ช่วงนี้เลี้ยงหมาตัวใหม่ เป็นพันธุ์คอร์กี้ ชื่อมะม่วง",
   "เสาร์นี้ผมจะไปเที่ยวเชียงรายกับแฟน"],
  "qs": ["ผมชื่ออะไร", "หมาของผมชื่ออะไร", "ผมทำงานที่จังหวัดอะไร", "เสาร์นี้ผมจะไปไหน",
         "แมวของผมชื่ออะไร", "ทำไมท้องฟ้าถึงเป็นสีฟ้า"]},
 {"name": "EN 5 facts", "msgs": [
   "hey, so my sister Laura just moved to Denver last week",
   "i finally booked my dentist appointment for march 14th",
   "been learning the cello for about two months now, it's hard lol",
   "my favorite food lately is green curry from the place near my office",
   "oh and my laptop password hint is 'blue whale' if i forget"],
  "qs": ["where did my sister move to?", "when is my dentist appointment?", "what instrument am i learning?",
         "what's my favorite food lately?", "what's my password hint?", "what is my brother's name?",
         "can you recommend a good book about history?"]},
 {"name": "mixed 7 facts", "msgs": [
   "วันนี้เพิ่งรู้ว่าแพ้กุ้ง หมอบอกให้เลี่ยงอาหารทะเล",
   "my car is a white honda civic 2019",
   "ลูกสาวผมชื่อน้องฟ้า อายุ 6 ขวบ",
   "i usually go jogging at lumpini park in the morning",
   "เบอร์ห้องคอนโดผมคือ 1207",
   "my boss's name is Mr. Tanaka",
   "ผมชอบกาแฟอเมริกาโน่เย็นไม่ใส่น้ำตาล"],
  "qs": ["ผมแพ้อะไร", "what car do i drive?", "ลูกสาวผมชื่ออะไร", "where do i go jogging?",
         "ห้องคอนโดผมเบอร์อะไร", "what's my boss's name?", "ผมชอบกาแฟแบบไหน", "what is my wife's name?"]},
]
res = {"ckpt": ckpt, "variant": variant, "scenarios": []}
t0 = time.time()
with torch.no_grad():
    for sc in SCEN:
        T.live_episode(w, {"sessions": [{"msgs": sc["msgs"], "gap": 0}], "final_gap": 0})
        qa = [{"q": q, "a": ask(q)} for q in sc["qs"]]
        res["scenarios"].append({"name": sc["name"], "told": sc["msgs"], "qa": qa})
        print(json.dumps(res["scenarios"][-1], ensure_ascii=False, indent=1), flush=True)
    w.memory.reset_memory()
    res["no_memory"] = [{"q": q, "a": ask(q)} for q in ["ผมชื่ออะไร", "what car do i drive?"]]
res["sec"] = round(time.time() - t0)
json.dump(res, open(out, "w"), ensure_ascii=False, indent=2)
print("DEMO_DONE", res["sec"], flush=True)
