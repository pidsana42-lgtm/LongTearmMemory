"""a7 probe (Carbon spec, trimmed): static tensors, slot load/blur after consolidate, top slot cosine, ||y_fast|| vs ||y_med||.
Run from ~/LongTearmMemory with the v21a env + SLOT_PROBE=1: python3 ops/evals/a7_probe.py <ckpt> out.json"""
import json, os, sys, random
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode
from train_v4 import live_episode
ckpt, out = sys.argv[1], sys.argv[2]
cfg = ProjectConfig(dtype=torch.float32, device="mps", **train_nested.variant_options("v9big"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
m = w.memory
r = {"res_scale": float(m.res_scale.detach().float().mean()), "rls_gain": float(getattr(m, "rls_gain", torch.tensor(0.)).detach()),
     "conf_bias": float(m.conf_mlp.bias), "conf_w3": float(m.conf_w3)}
K = F.normalize(m.slot_keys.detach(), dim=-1)
G = K @ K.transpose(-1, -2); G = G - torch.eye(G.shape[-1], device=G.device)
r["slotkey_offdiag_max"], r["slotkey_offdiag_p99"] = float(G.max()), float(G.flatten().quantile(.99) if G.numel() < 16e6 else G.flatten()[::7].quantile(.99))
data = load_multifact("dataset/multifact_test.jsonl"); rng = random.Random(1)
loads, blur, scos, yn, nbuf = [], [], [], [], []
for i in range(10):
    sc = rng.choice(data); ep = _episode([sc], random.Random(i))
    m.__dict__["_slot_cos"] = []; m.__dict__["_ynorm"] = []
    with torch.no_grad():
        live_episode(w, ep)
        V = m.slot_values.detach() if m.slot_values.dim() == 3 else m.slot_values.detach()[0]
        nz = V.norm(dim=-1) > 1e-6
        loads.append(nz.sum(-1).tolist())
        if nz.sum() > 1:
            Vn = F.normalize(V[nz], dim=-1); C = Vn @ Vn.T; n = C.shape[0]
            off = C[~torch.eye(n, dtype=torch.bool, device=C.device)]
            blur.append((float(off.mean()), float(off.max()), n))
        m.__dict__["_slot_cos"] = []; m.__dict__["_ynorm"] = []
        q, _, v = ep["qa"][0]
        a = w.generate(q, max_new_tokens=16, update_memory=False)
        scos.append(sum(m._slot_cos) / max(1, len(m._slot_cos))); yn += m._ynorm[:1]
r.update({"slot_load_per_expert": loads, "slot_value_cos_mean_max_n": blur, "q_top_slot_cos": scos,
          "ynorm_fast_med_at_q": yn})
json.dump(r, open(out, "w"), indent=1); print(json.dumps(r)[:3000])
