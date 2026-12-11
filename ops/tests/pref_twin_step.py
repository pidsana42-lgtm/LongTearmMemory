"""One-step PREF_TWIN backward test on MPS (f1 fix check). Uses the local v27 ckpt (v21a-family config)."""
import os, sys, time, random, json
sys.path.insert(0, os.path.expanduser("~/LongTearmMemory"))
import torch, train_v4 as T, train_nested, multifact
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
dev = "mps"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options("v29a"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, os.path.expanduser("~/LongTearmMemory/ops/ckpts/v27_s100_blank.pt"))
lora = T.add_lora_all(w, 16, start_layer=6)
params = [p for m in w.mems for p in m.parameters() if p.requires_grad] + [p for m in lora for p in (m.A, m.B)]
opt = torch.optim.AdamW(params, lr=1e-5)
multifact.MULTIFACT[:] = multifact.load_multifact(os.path.expanduser("~/LongTearmMemory/dataset/multifact_train_nearmiss.jsonl"))
rng = random.Random(1)
for i in range(3):
    ep = multifact.multifact_episode(rng); ep.setdefault("final_gap", 0)
    t0 = time.time()
    loss, info = T.run_multi(w, ep, dev)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); torch.mps.synchronize()
    print(json.dumps({"ep": i, "sec": round(time.time() - t0, 1), "loss": round(float(loss), 3),
                      **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items() if k.startswith("pref")},
                      "stats": {k: [round(x, 2) for x in v] for k, v in T.PREF_STATS.items()},
                      "GB": round(torch.mps.driver_allocated_memory() / 1e9, 2)}), flush=True)
print("STEP_TEST_DONE", flush=True)
