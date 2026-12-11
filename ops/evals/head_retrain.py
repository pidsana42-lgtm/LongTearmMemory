"""v31 step 1 (f6/E3 follow-up): retrain ONLY the L18 abstain head; every other parameter frozen.
E3 showed the head's own features separate told vs value-removed twin (5-fold logreg AUROC .91) while p_found does not
(.56), because conf_x (prompt style) dominates. Here: CONF_X_OFF=1 (head sees only c1..c6) and BCE on p_found at
the question end (p0) and at the value slot of the restated frame: told -> 1, twin -> 0. Training scenarios only.
Run: CONF_X_OFF=1 python3 ops/evals/head_retrain.py <init_ckpt> v9big <n_eps> <out_ckpt>"""
import json, os, random, sys, time
os.environ["FEAT_PROBE"] = "1"
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode

assert os.environ.get("CONF_X_OFF") == "1"
ckpt, variant, n_eps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
dev = "cuda"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
tok, mem = w.tokenizer, w.memory
mems = [w.memory] + list(getattr(w, "extra_memories", {}).values())
for p_ in w.model.parameters():
    p_.requires_grad_(False)
head = [p_ for n_, p_ in mem.named_parameters() if n_.split(".")[0] in ("conf_mlp", "conf_w3", "conf_w5")]
for p_ in head:
    p_.requires_grad_(True)
print("trainable head params:", sum(p_.numel() for p_ in head), flush=True)
opt = torch.optim.Adam(head, lr=float(os.environ.get("HEAD_LR", 0.3)))


def prompt_ids(q):
    return tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False), add_special_tokens=False).input_ids


def twin_episode(ep, v):
    vl = v.lower()
    sess = [dict(s, msgs=[m for m in s["msgs"] if vl not in m.lower()]) for s in ep["sessions"]]
    return None if sum(len(s["msgs"]) for s in sess) == 0 else dict(ep, sessions=sess)


data = [s for s in load_multifact("dataset/multifact_train.jsonl") if len(s["facts"]) >= 3]
SEED = int(os.environ.get("HEAD_SEED", 7)); rng = random.Random(SEED)
t0, log, acc, nb = time.time(), [], 8, 0
lossbuf = []
for e in range(n_eps):
    sc = rng.choice(data)
    ep = _episode([sc], random.Random(100000 * SEED + e), form="direct"); ep.setdefault("final_gap", 0)
    vals = [f["value"] for f in sc["facts"]]
    for q, a, v in ep["qa"][:3]:
        i = a.find(v)
        tw = twin_episode(ep, v)
        if i <= 0 or tw is None or v not in vals:
            continue
        p = prompt_ids(q)
        ids = p + tok(a[:i].rstrip(), add_special_tokens=False).input_ids
        poss = [len(p) - 1, len(ids) - 1]
        for cond, epc, y in (("told", ep, 1.0), ("twin", tw, 0.0)):
            with torch.no_grad():
                T.live_episode(w, epc)
            for m in mems:
                m.online_update = False
            with torch.enable_grad():
                w.model(input_ids=torch.tensor([ids], device=dev))
            for m in mems:
                m.online_update = True
            pf_det = mem.__dict__["_pf_now"][0, poss, 0]
            # recompute the head logit with grad from the stored features (same formula as nested_memory carbon branch)
            ft = mem.__dict__["_feats"][0, poss]                       # (2, 6): c1 c2 c3 c4 c5 c6 (FEAT_PROBE)
            feats = ft[:, [0, 1, 3, 4, 5]]
            cx = torch.zeros(len(poss), 16, device=dev)
            logit = mem.conf_mlp(torch.cat([cx, feats], -1)) + F.softplus(mem.conf_w3) * ft[:, 2:3]
            if hasattr(mem, "conf_w5"):
                logit = logit + F.softplus(mem.conf_w5) * (ft[:, 4:5] - 0.25)
            assert torch.allclose(torch.sigmoid(logit.detach()).squeeze(-1), pf_det, atol=1e-3), (torch.sigmoid(logit).squeeze(-1), pf_det)
            loss = F.binary_cross_entropy_with_logits(logit.squeeze(-1), torch.full((len(poss),), y, device=dev))
            (loss / acc).backward(); nb += 1; lossbuf.append((cond, float(loss), [round(float(x), 3) for x in pf_det]))
            if nb % acc == 0:
                opt.step(); opt.zero_grad()
    if (e + 1) % 20 == 0:
        lt = [l for c, l, _ in lossbuf[-60:] if c == "told"]; lw = [l for c, l, _ in lossbuf[-60:] if c == "twin"]
        pt = [x[1] for c, _, x in lossbuf[-60:] if c == "told"]; pw = [x[1] for c, _, x in lossbuf[-60:] if c == "twin"]
        rec = {"ep": e + 1, "loss_told": round(sum(lt) / max(1, len(lt)), 3), "loss_twin": round(sum(lw) / max(1, len(lw)), 3),
               "pf_told_vslot": round(sum(pt) / max(1, len(pt)), 3), "pf_twin_vslot": round(sum(pw) / max(1, len(pw)), 3),
               "sec": round(time.time() - t0)}
        log.append(rec); print("[head]", json.dumps(rec), flush=True)
opt.step(); opt.zero_grad()
T.save_model(w, out)
json.dump(log, open(out + ".log.json", "w"), indent=1)
print("[head] saved", out, {n_: (p_.detach().flatten()[-8:].tolist() if p_.numel() > 1 else float(p_)) for n_, p_ in mem.named_parameters() if n_.split(".")[0] in ("conf_mlp", "conf_w3", "conf_w5")}, flush=True)
