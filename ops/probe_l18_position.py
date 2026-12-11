"""Token-level M readout probe (matches the TRAINING read loss): decode fast_out(M @ q) at the answer-prefix
token with Qwen's final norm + lm_head and check the first value token (read language) is top-1 / top-10.
Inputs = real memory-module inputs (memory ON upstream). Baseline + key-fix variants via feat_override."""
import inspect, json, random, sys, time, textwrap, copy
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "xling_lab"))
import run_key_fix_probe as P
from train_v3 import _lm_decode

src = textwrap.dedent(inspect.getsource(P.extract_all_sequences)).replace("def extract_all_sequences(", "def extract_real(")
src = src.replace("w.bypass_memory = True", "w.bypass_memory = False\n    MEMMOD = {12: w.extra_memories[12], 18: w.memory, 22: w.extra_memories[22]}\n    for _m in w.mems: _m.online_update = False")
src = src.replace("handles.append(w.model.model.layers[li].register_forward_hook(make_hook(li)))",
                  "handles.append(MEMMOD[li].register_forward_pre_hook(lambda _m, inp, li=li: captured.__setitem__(li, inp[0][0].detach().to(dtype=torch.float16, device='cpu'))))")
src = src.replace("_ = w.model(input_ids=", "[_m.reset_memory() for _m in w.mems]\n        captured['ids'] = enc.input_ids[0].clone()\n        _ = w.model(input_ids=")
src = src.replace("return {li: captured[li].clone() for li in layers_to_capture}, offsets",
                  "d = {li: captured[li].clone() for li in layers_to_capture}; d['ids'] = captured['ids']; return d, offsets")
for s in ("register_forward_pre_hook", "captured['ids']", "d['ids']"):
    assert s in src, s
ns = dict(vars(P)); exec(src, ns); extract_real = ns["extract_real"]

ev = textwrap.dedent(inspect.getsource(P.eval_m_value_readout)).replace("def eval_m_value_readout(", "def eval_tok(")
cut = ev.index("    res = {")
ev = ev[:cut] + textwrap.dedent('''
    return y_read_ans
''').replace("\n", "\n    ").rstrip() + "\n"
exec(ev, ns); eval_tok = ns["eval_tok"]

t0 = time.time()
pairs = [json.loads(l) for l in open(P.PAIRS_FILE, encoding="utf-8")]
rng = random.Random(20261130); perm = list(range(200)); rng.shuffle(perm)
ep8 = [perm[i:i + 8] for i in range(0, 200, 8)]; ep1 = [[i] for i in range(200)]
device = "mps" if torch.backends.mps.is_available() else "cpu"
cfg = P.ProjectConfig(base_model=str(P.BASE_MODEL_DIR), device=device, dtype=torch.float32, **P.VARIANTS["v9big"])
w = P.QwenMemoryWrapper(cfg=cfg, memory_type="nested"); w.tokenizer = P.load_exact_tokenizer(P.BASE_MODEL_DIR)
st = torch.load(P.CKPT_BLANK, map_location="cpu", weights_only=False); w.model.load_state_dict(st, strict=False); w.model.to(device)
data = extract_real(w, pairs, [12, 18, 22])
for m in w.mems: m.online_update = True
print(f"[extract] done {time.time()-t0:.0f}s", flush=True)

def score_pos(mem, y_read, eps):
    pos_of = {i: p for ep in eps for p, i in enumerate(ep)}
    res = {}
    for dname, wl, rl in P.DIRECTIONS:
        y = y_read[(wl, rl)]
        with torch.no_grad():
            logits = _lm_decode(w, mem.fast_out(y.to(device).float()).to(device))
        tgt = torch.tensor([data[wl][i]["stmt_chat"]["h"]["ids"][data[wl][i]["stmt_chat"]["t_val0"]] for i in range(len(pairs))], device=device)
        hit = (logits.argmax(-1) == tgt).float().cpu()
        res[dname] = [round(float(hit[[i for i in range(len(pairs)) if pos_of[i] == p]].mean()), 3) for p in range(8)]
    return res

proj18 = P.KeyQueryProj(st, "memory_layer")
msrc = inspect.getsource(P.main); b = msrc.index("    def make_m_feat_override"); e = msrc.index("    part2_m_verify = {}")
exec(textwrap.dedent(msrc[b:e]), ns); make_ov = ns["make_m_feat_override"]
out = {}
for nm, eps in (("8fact", ep8),):
    r = score_pos(w.memory, eval_tok(w.memory, data, 18, eps), eps)
    out[nm] = r
    for d, v in r.items():
        print(f"[pos L18 {nm}] {d} top1 by position told (1st..8th): {v}", flush=True)
json.dump(out, open(ROOT / "ops" / "probe_l18_position.json", "w"), indent=1)
print(f"POS_DONE {time.time()-t0:.0f}s", flush=True)
