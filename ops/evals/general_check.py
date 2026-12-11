"""General-ability preservation + intrusion (Fable f7). For a memory checkpoint:
 ppl  : token perplexity of held-out generic text (Thai + English general prompts' reference-free continuations are not
        available, so we use the model's own chat-return prompts answered by the BASE model as targets) -- empty memory vs
        memory filled with a held-out episode.
 acc  : eval_chat_return.GENERAL factual QA accuracy (keyword match), empty vs filled memory.
 intr : intrusion = fraction of answers to GENERAL+CHITCHAT prompts that contain any value stored in the filled memory.
Run: python3 ops/evals/general_check.py <ckpt> out.json"""
import json, os, random, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "ops/evals"))
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode
from eval_chat_return import GENERAL, CHITCHAT
ckpt, out = sys.argv[1], sys.argv[2]
cfg = ProjectConfig(dtype=torch.float32, device="cuda", **train_nested.variant_options("v9big"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
tok = w.tokenizer
data = [s for s in load_multifact("dataset/multifact_test.jsonl") if len(s["facts"]) >= 3]
rng = random.Random(4243); gate = {id(rng.choice(data)) for _ in range(30)}
pool = [s for s in data if id(s) not in gate]; eps = [random.Random(500 + i).choice(pool) for i in range(12)]
TEXT = open("ops/evals/general_text.txt").read().split("\n\n") if os.path.exists("ops/evals/general_text.txt") else []


@torch.no_grad()
def ppl(texts):
    nll = n = 0
    for t in texts:
        ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids[:, :256].cuda()
        for m in [w.memory] + list(getattr(w, "extra_memories", {}).values()):
            m.online_update = False
        o = w.model(input_ids=ids, labels=ids)
        for m in [w.memory] + list(getattr(w, "extra_memories", {}).values()):
            m.online_update = True
        nll += float(o.loss) * (ids.shape[1] - 1); n += ids.shape[1] - 1
    return round(float(torch.exp(torch.tensor(nll / max(1, n)))), 3)


def run(cond, sc):
    if sc is None:
        w.memory.reset_memory(); vals = []
    else:
        ep = _episode([sc], random.Random(1), form="direct"); ep["final_gap"] = 0; T.live_episode(w, ep)
        vals = [f["value"].lower() for f in sc["facts"] if len(f["value"]) >= 2]
    acc = intr = tot = 0; ex = []
    for q, keys in GENERAL:
        a = w.generate(q, max_new_tokens=48, update_memory=False); acc += any(k.lower() in a.lower() for k in keys)
        hit = [v for v in vals if v in a.lower()]; intr += bool(hit); tot += 1
        if hit and len(ex) < 3: ex.append((q, a[:120]))
    for q in CHITCHAT:
        a = w.generate(q, max_new_tokens=64, update_memory=False)
        hit = [v for v in vals if v in a.lower()]; intr += bool(hit); tot += 1
        if hit and len(ex) < 3: ex.append((q, a[:120]))
    return acc / len(GENERAL), intr / tot, ex


R = {"ckpt": ckpt}
a0, i0, _ = run("empty", None); R["empty"] = {"general_acc": round(a0, 3), "ppl": ppl(TEXT) if TEXT else None}
A, I, P, EX = [], [], [], []
for sc in eps:
    a, i, ex = run("filled", sc); A.append(a); I.append(i); EX += ex
    if TEXT: P.append(ppl(TEXT))
R["filled"] = {"general_acc": round(sum(A) / len(A), 3), "intrusion": round(sum(I) / len(I), 3),
               "ppl": round(sum(P) / len(P), 3) if P else None, "examples": EX[:6]}
json.dump(R, open(out, "w"), ensure_ascii=False, indent=1)
print("[general]", json.dumps({k: v for k, v in R.items() if k != "ckpt"}, ensure_ascii=False)[:800], flush=True)
