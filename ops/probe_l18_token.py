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

def score(mem, y_read):
    res = {}
    for dname, wl, rl in P.DIRECTIONS:
        y = y_read[(wl, rl)]
        with torch.no_grad():
            logits = _lm_decode(w, mem.fast_out(y.to(device).float()).to(device))
        tgt = torch.tensor([data[rl][i]["qa_chat"]["h"]["ids"][data[rl][i]["qa_chat"]["t_ans_val0"]] for i in range(len(pairs))], device=device)
        top = logits.topk(10, dim=-1).indices
        res[dname] = {"top1": round((top[:, 0] == tgt).float().mean().item(), 4), "top10": round((top == tgt[:, None]).any(-1).float().mean().item(), 4)}
    return res

proj18 = P.KeyQueryProj(st, "memory_layer")
msrc = inspect.getsource(P.main); b = msrc.index("    def make_m_feat_override"); e = msrc.index("    part2_m_verify = {}")
exec(textwrap.dedent(msrc[b:e]), ns); make_ov = ns["make_m_feat_override"]
out = {}
specs = [("L12", "orig_t1", None), ("L22", "orig_t1", None), ("L18", "orig_t1", None),
         ("L18", "ep8_causal_post_feat_t1", ("ep8_content", "post_feat", 1)), ("L18", "ctx_w8_only", ("none", "post_feat", 8)),
         ("L18", "turn_causal_both_ctx_w8", ("turn_content", "both", 8)), ("L18", "ep8_causal_both_ctx_w8", ("ep8_content", "both", 8))]
mods = {"L12": (w.extra_memories[12], 12), "L18": (w.memory, 18), "L22": (w.extra_memories[22], 22)}
for lname, label, spec in specs:
    mem, li = mods[lname]
    ov = None if spec is None else make_ov(proj18, *spec)
    r = {nm: score(mem, eval_tok(mem, data, li, eps, feat_override=ov)) for nm, eps in (("1fact", ep1), ("8fact", ep8))}
    out[f"{lname}_{label}"] = r
    f = lambda d: " ".join(f"{k}:{v['top1']*100:.0f}/{v['top10']*100:.0f}" for k, v in d.items())
    print(f"[tok {lname} {label:26s}] 1f {f(r['1fact'])} | 8f {f(r['8fact'])}", flush=True)
    json.dump(out, open(ROOT / "ops" / "probe_l18_token.json", "w"), indent=1)
print(f"TOKPROBE_DONE {time.time()-t0:.0f}s", flush=True)
