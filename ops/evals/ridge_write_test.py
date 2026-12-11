"""ZERO-TRAINING WRITE-RULE TEST (follows the oracle test, 2026-12-02).
Oracle showed: fixed-size M CAN hold the facts (lstsq ~2x normal); interference = overlapping keys under the Muon write.
Here: replace layer-18 M after telling with a JOINT ridge solve over the model's own write pairs
    M = argmin_M  sum_t g_t ||M k_t - v_t||^2 + lam ||M||^2       (k_t = key of token t-1, v_t = value of token t, g_t = write gate)
i.e. the exact least-squares answer the online delta/Muon rule only approximates -> overlapping keys are de-correlated.
Variants: ridge (raw scale), ridge_s (rescaled to ||M_normal||_F), and normal. Same scenarios as oracle_test.py (seed 4242).
Run from ops/localrun: USE_MPS=1 python ~/LongTearmMemory/ops/evals/ridge_write_test.py <ckpt> <variant> <n_per_bucket> <out.json>"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd())
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, BUCKETS

ckpt, variant = sys.argv[1], sys.argv[2]
NPB = int(sys.argv[3]) if len(sys.argv) > 3 else 10
out_path = sys.argv[4] if len(sys.argv) > 4 else "ridge.json"
LAMS = [float(x) for x in os.environ.get("RIDGE_LAMS", "0.1,1").split(",")]
t0 = time.time()
dev = "mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
mem = w.memory
dk = mem.d_key
STATE = ("M", "S", "slot_values", "expert_strength", "ep_x", "ep_s")
snap = lambda: [{k: getattr(m, k).detach().clone() for k in STATE} for m in w.mems]
def restore(s):
    for m, d in zip(w.mems, s):
        for k in STATE:
            getattr(m, k).copy_(d[k])
        m._grad_state = None

PAIRS = []
def _pre(mod, args):
    h = args[0]
    if mod.online_update and h.shape[1] > 1 and PAIRS is not None:
        with torch.no_grad():
            x = mod.in_norm(h.float())
            k = mod._feat(x, query=False)[:, :-1]
            v = mod.Wv(x)[:, 1:]
            g = torch.sigmoid(mod.gate_write(x))[:, 1:, 0]
            PAIRS.append((k[0].cpu().double(), v[0].cpu().double(), g[0].cpu().double()))
mem.register_forward_pre_hook(_pre)

def ridge(lam):
    K = torch.cat([p[0] for p in PAIRS]); V = torch.cat([p[1] for p in PAIRS]); G = torch.cat([p[2] for p in PAIRS])
    A = (K * G[:, None]).T @ K + lam * torch.eye(dk, dtype=K.dtype)
    B = (V * G[:, None]).T @ K                                       # (d_mem, dk)
    return torch.linalg.solve(A, B.T).T                               # B A^-1  (A symmetric)

data = load_multifact("dataset/multifact_test.jsonl")
rng = random.Random(4242)
res = {}
with torch.no_grad():
    for key, lo, hi in BUCKETS:
        if key == "mf_1":
            continue
        pool = [s for s in data if lo <= s["n"] <= hi]
        conds = ["normal"] + [f"ridge_{l:g}" for l in LAMS] + [f"ridge_s_{l:g}" for l in LAMS]
        C = {c: [0, 0] for c in conds}
        for sc in rng.sample(pool, min(NPB, len(pool))):
            PAIRS = []
            T.live_episode(w, {"sessions": [{"msgs": sc["messages"], "gap": 0}], "final_gap": 0})
            pairs, PAIRS = PAIRS, None
            S0 = snap(); Mn = mem.M.detach().cpu().double()
            Ms = {"normal": None}
            PAIRS = pairs
            for l in LAMS:
                R = torch.zeros_like(Mn); R[:, :dk] = ridge(l)
                Ms[f"ridge_{l:g}"] = R
                Ms[f"ridge_s_{l:g}"] = R * (Mn.norm() / R.norm().clamp(min=1e-9))
            PAIRS = None
            for c in conds:
                restore(S0)
                if Ms[c] is not None:
                    mem.M.copy_(Ms[c].float().to(dev))
                for f in sc["facts"]:
                    a = w.generate(f["question"], max_new_tokens=32, update_memory=False)
                    C[c][0] += int(f["value"].lower() in a.lower()); C[c][1] += 1
            PAIRS = []
        res[key] = {c: round(h / max(1, n), 3) for c, (h, n) in C.items()}
        res[key]["n_facts"] = C["normal"][1]
        print(f"[ridge] {key}", json.dumps(res[key]), f"{time.time()-t0:.0f}s", flush=True)
        json.dump({"ckpt": ckpt, "variant": variant, "res": res}, open(out_path, "w"), indent=2)
print("[ridge] done", round(time.time() - t0), "s", flush=True)
