"""a3 diagnostic (Carbon's 3 toggles), zero training, one ckpt, MEM_ABSTAIN=carbon.
cond normal | pf1 (L18 p_found forced 1.0) | l22off (L22 memory output dropped wherever L18 p_found<0.5).
Also logs mean L18 p_found at the last prompt token for never vs told questions.
Run from ~/LongTearmMemory: MEM_ABSTAIN=carbon USE_MPS=1 python3 ops/evals/abstain_diag.py <ckpt> v9big 60 out.json"""
import json, os, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "ops/evals"))
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact
import never_told as NT

ckpt, variant, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = sys.argv[4]
dev = "mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
L18 = w.memory
L22 = w.extra_memories.get(22)
print("extra layers", list(w.extra_memories.keys()), flush=True)
STATE = {"l22off": False}

def l22_hook(mod, args, output):
    if not STATE["l22off"]:
        return output
    pf = L18.__dict__.get("_pf_now")
    if pf is None:
        return output
    h = args[0]
    keep = (pf[..., :1] >= 0.5).to(output.dtype)
    if keep.shape[:2] != output.shape[:2]:
        keep = keep[:, -output.shape[1]:]
    return h * (1 - keep) + output * keep
L22.register_forward_hook(l22_hook)

# log p_found at the last prompt token of each question (prefill)
PF = {"cur": None}
orig_gen = w.generate
def gen(q, **kw):
    PF["cur"] = None
    def once(mod, a, o):
        if PF["cur"] is None and L18.__dict__.get("_pf_now") is not None:
            PF["cur"] = float(L18.__dict__["_pf_now"][0, -1, 0])
    hk = L18.register_forward_hook(once)
    try:
        return orig_gen(q, **kw)
    finally:
        hk.remove(); LOG.append(PF["cur"])
w.generate = gen

data = load_multifact("dataset/multifact_test.jsonl")
res = {}
for cond in ("normal", "pf1", "l22off"):
    t0 = time.time()
    os.environ.pop("PF_FORCE", None)
    if cond == "pf1":
        os.environ["PF_FORCE"] = "1.0"
    STATE["l22off"] = cond == "l22off"
    LOG = []
    r = NT.run(w, data, n_pairs=n)
    pn, pt = LOG[0::2], LOG[1::2]   # run() alternates never question, told question
    m = lambda xs: round(sum(x for x in xs if x is not None) / max(1, sum(x is not None for x in xs)), 3)
    r["pf_never_q"], r["pf_told_q"] = m(pn), m(pt)
    r.pop("samples", None)
    res[cond] = r
    print(f"[diag] {cond}", json.dumps(r), f"{time.time()-t0:.0f}s", flush=True)
    json.dump({"ckpt": ckpt, "res": res}, open(out, "w"), indent=2)
os.environ.pop("PF_FORCE", None)
print("[diag] done", flush=True)
