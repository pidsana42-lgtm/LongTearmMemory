"""a12 split of problem 6 on L18 (RLS): (a) cos(y_fast, fast_out(v_bar)); (b) template collapse: offdiag cos of q at p0 vs q content-mean;
(c) offdiag cos of written keys (w_t>.05); (d) offdiag cos of JEPA value targets of the episode's facts."""
import json, os, sys, random
os.environ["FAST_PROBE"] = "1"
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode
def offd(X):
    X = F.normalize(X.float(), dim=-1); C = X @ X.T; n = C.shape[0]
    return round(float(C[~torch.eye(n, dtype=torch.bool, device=C.device)].mean()), 3)
cfg = ProjectConfig(dtype=torch.float32, device="mps", **train_nested.variant_options("v9big"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, sys.argv[1]); w.model.eval()
m = w.memory; tok = w.tokenizer
cap = {}
def hook(mod, a, o):
    x = mod.in_norm(a[0].float()); q = mod._feat(x, query=True)
    M = mod._current_state(1)[0]
    cap["yf"] = mod.fast_out(mod._mem_read(M[:1], q[:1]))[0, -1]; cap["q_p0"] = q[0, -1]; cap["q_c"] = q[0, 3:-9].mean(0)
m.register_forward_hook(hook)
data = load_multifact("dataset/multifact_test.jsonl"); rng = random.Random(3); out = []
for e in range(3):
    sc = rng.choice([s for s in data if len(s["facts"]) >= 5]); ep = _episode([sc], random.Random(e))
    m.__dict__["_probe_kv"] = []
    with torch.no_grad():
        T.live_episode(w, ep)
        K = torch.cat([k for k, *_ in m._probe_kv]); V = torch.cat([v for _, v, *_ in m._probe_kv]); W = torch.cat([wt for _, _, wt, *_ in m._probe_kv])
        vbar = (W[:, None] * V).sum(0) / W.sum().clamp(min=1e-6)
        yv = m.fast_out(vbar[None])[0]
        qs = [q for q, _, _ in ep["qa"]][:4] + ["what is my cat's name?", "เมืองหลวงของฝรั่งเศสคืออะไร"]
        YF, QP, QC = [], [], []
        for q in qs:
            ids = tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False),
                      return_tensors="pt", add_special_tokens=False).input_ids.to("mps")
            m.online_update = False; w.model(input_ids=ids); m.online_update = True
            YF.append(cap["yf"]); QP.append(cap["q_p0"]); QC.append(cap["q_c"])
        YF = torch.stack(YF)
        tg = torch.stack([T._value_targets(w, f["value"], "mps")[0].float().reshape(-1, YF.shape[-1]).mean(0) for f in sc["facts"]])
        out.append({"a_cos_yf_vbar": round(float(F.cosine_similarity(YF, yv[None].expand_as(YF), dim=-1).mean()), 3),
                    "b_q_p0_offdiag": offd(torch.stack(QP)), "b_q_content_offdiag": offd(torch.stack(QC)),
                    "c_written_k_offdiag": offd(K[W > 0.05]) if (W > 0.05).sum() > 1 else None, "n_written": int((W > 0.05).sum()),
                    "d_jepa_target_offdiag": offd(tg), "yf_offdiag": offd(YF)})
print(json.dumps(out, indent=1)); json.dump(out, open("ops/evals/yfast_split_v21a.json", "w"), indent=1)
