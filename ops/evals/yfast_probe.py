"""Problem 6 probe: is L18 y_fast (fast-memory read) a near-constant direction across different questions?
Logs y_fast and y_med at the last prompt token for 6 questions after one episode; prints pairwise cosines + norms. Also per layer."""
import json, os, sys, random
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode
from train_v4 import live_episode
cfg = ProjectConfig(dtype=torch.float32, device="mps", **train_nested.variant_options("v9big"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, sys.argv[1]); w.model.eval()
layers = {"L18": w.memory, **{f"L{k}": m for k, m in w.extra_memories.items()}}
cap = {}
def mk(name, m):
    def hook(mod, args, out):
        x = mod.in_norm(args[0].float())
        q = mod._feat(x, query=True)
        M = mod._current_state(1)[0]
        yf = mod.fast_out(mod._mem_read(M[:1], q[:1]))[0, -1]
        cap[name] = yf.detach()
    return hook
for n, m in layers.items():
    m.register_forward_hook(mk(n, m))
data = load_multifact("dataset/multifact_test.jsonl"); rng = random.Random(3)
res = {}
for e in range(3):
    sc = rng.choice([s for s in data if len(s["facts"]) >= 5]); ep = _episode([sc], random.Random(e))
    qs = [q for q, _, _ in ep["qa"]][:4] + ["what is my cat's name?", "เมืองหลวงของฝรั่งเศสคืออะไร"]
    Y = {n: [] for n in layers}
    with torch.no_grad():
        live_episode(w, ep)
        for q in qs:
            cap.clear()
            tok = w.tokenizer
            ids = tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
                      return_tensors="pt", add_special_tokens=False).input_ids.to("mps")
            for m in layers.values(): m.online_update = False
            w.model(input_ids=ids)
            for m in layers.values(): m.online_update = True
            for n in layers: Y[n].append(cap[n])
    for n in layers:
        Yn = torch.stack(Y[n]); C = F.normalize(Yn, dim=-1) @ F.normalize(Yn, dim=-1).T
        off = C[~torch.eye(len(qs), dtype=torch.bool, device=C.device)]
        res.setdefault(n, []).append({"cos_mean": round(float(off.mean()), 3), "cos_min": round(float(off.min()), 3),
                                      "norm_mean": round(float(Yn.norm(dim=-1).mean()), 2)})
print(json.dumps(res, indent=1)); json.dump(res, open("ops/evals/yfast_probe_v21a.json", "w"), indent=1)
