"""Can v17/v18-style training run on this Mac (M4 16GB, MPS)? Times + memory of real multifact episodes fwd+bwd with LoRA r16 L6-23."""
import os, sys, time, random, json
os.environ.setdefault("CTX_KALIGN", "0.3"); os.environ.setdefault("LORA_START", "6")
sys.path.insert(0, os.path.expanduser("~/LongTearmMemory"))
import torch, train_v4 as T, train_nested, multifact
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
dev = "mps"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options("v18"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, os.path.expanduser("~/LongTearmMemory/ops/ckpts/v13c_s200_blank.pt"))
lora = T.add_lora_all(w, 16, start_layer=6)
params = [p for m in w.mems for p in m.parameters() if p.requires_grad] + [p for m in lora for p in (m.A, m.B)]
print("trainable", sum(p.numel() for p in params), flush=True)
opt = torch.optim.AdamW(params, lr=1e-5)
multifact.MULTIFACT[:] = multifact.load_multifact(os.path.expanduser("~/LongTearmMemory/dataset/multifact_train.jsonl"))
rng = random.Random(0)
for i in range(4):
    ep = multifact.multifact_episode(rng)
    t0 = time.time()
    loss, info = T.run_multi(w, ep, dev)
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); torch.mps.synchronize()
    print(json.dumps({"ep": i, "n_qa": len(ep["qa"]), "sec": round(time.time() - t0, 1), "loss": round(float(loss), 3),
                      "kal": round(info.get("kal", 0), 3), "mps_alloc_GB": round(torch.mps.current_allocated_memory() / 1e9, 2),
                      "mps_driver_GB": round(torch.mps.driver_allocated_memory() / 1e9, 2)}), flush=True)
print("BENCH_DONE", flush=True)
