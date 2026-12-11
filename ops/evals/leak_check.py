"""Does anything survive reset_memory? A: tell EN5 (Laura) -> tell mixed7 -> ask. B: fresh process state, tell only mixed7 -> ask.
Also compare all memory buffers after reset to zeros."""
import os, sys, json
sys.path.insert(0, os.getcwd())
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
dev = "mps"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options("v9big"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, sys.argv[1]); w.model.eval()
EN5 = ["hey, so my sister Laura just moved to Denver last week", "i finally booked my dentist appointment for march 14th",
       "been learning the cello for about two months now, it's hard lol", "my favorite food lately is green curry from the place near my office",
       "oh and my laptop password hint is 'blue whale' if i forget"]
MIX = ["วันนี้เพิ่งรู้ว่าแพ้กุ้ง หมอบอกให้เลี่ยงอาหารทะเล", "my car is a white honda civic 2019", "ลูกสาวผมชื่อน้องฟ้า อายุ 6 ขวบ",
       "i usually go jogging at lumpini park in the morning", "เบอร์ห้องคอนโดผมคือ 1207", "my boss's name is Mr. Tanaka", "ผมชอบกาแฟอเมริกาโน่เย็นไม่ใส่น้ำตาล"]
Q = ["what is my wife's name?", "what is my sister's name?", "where did my sister move to?"]
ep = lambda m: {"sessions": [{"msgs": m, "gap": 0}], "final_gap": 0}
ask = lambda q: w.generate(q, max_new_tokens=30, update_memory=False).strip()
with torch.no_grad():
    T.live_episode(w, ep(MIX)); B = {q: ask(q) for q in Q}           # mixed only (memory clean before)
    T.live_episode(w, ep(EN5)); T.live_episode(w, ep(MIX)); A = {q: ask(q) for q in Q}   # EN5 then mixed
    w.memory.reset_memory()
    nz = {f"L{i}.{k}": float(getattr(m, k).abs().sum()) for i, m in enumerate(w.mems) for k in ("M", "S", "slot_values", "ep_x")}
    es = [float(m.expert_strength.sum()) for m in w.mems]
print(json.dumps({"mixed_only": B, "en5_then_mixed": A, "after_reset_abs_sums": nz, "expert_strength": es}, ensure_ascii=False, indent=1))
