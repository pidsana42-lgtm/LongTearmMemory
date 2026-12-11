"""Corrected L18 probe: capture the ACTUAL input of each memory module (memory ON upstream, empty state,
no online writes during capture) instead of bypass_memory=True layer outputs. Then redo M readout (orig)
and the top key-fix variants at L18 with the same code as xling_lab/run_key_fix_probe.py."""
import inspect, json, random, sys, time, textwrap
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "xling_lab"))
import run_key_fix_probe as P

src = textwrap.dedent(inspect.getsource(P.extract_all_sequences))
src = src.replace("def extract_all_sequences(", "def extract_real(")
src = src.replace("w.bypass_memory = True", "w.bypass_memory = False\n    MEMMOD = {12: w.extra_memories[12], 18: w.memory, 22: w.extra_memories[22]}\n    for _m in w.mems: _m.online_update = False")
src = src.replace("handles.append(w.model.model.layers[li].register_forward_hook(make_hook(li)))",
                  "handles.append(MEMMOD[li].register_forward_pre_hook(lambda _m, inp, li=li: captured.__setitem__(li, inp[0][0].detach().to(dtype=torch.float16, device='cpu'))))")
src = src.replace("_ = w.model(input_ids=", "[_m.reset_memory() for _m in w.mems]\n        _ = w.model(input_ids=")
for s in ("w.bypass_memory = False", "register_forward_pre_hook", "reset_memory()"):
    assert s in src, s
ns = dict(vars(P)); exec(src, ns); extract_real = ns["extract_real"]

t0 = time.time()
pairs = [json.loads(l) for l in open(P.PAIRS_FILE, encoding="utf-8")]
pure_t = torch.tensor([i for i, p in enumerate(pairs) if p["subset"] == "pure_cross_script"])
rng = random.Random(20261130); perm = list(range(200)); rng.shuffle(perm)
ep8 = [perm[i:i + 8] for i in range(0, 200, 8)]; ep1 = [[i] for i in range(200)]
device = "mps" if torch.backends.mps.is_available() else "cpu"
cfg = P.ProjectConfig(base_model=str(P.BASE_MODEL_DIR), device=device, dtype=torch.float32, **P.VARIANTS["v9big"])
w = P.QwenMemoryWrapper(cfg=cfg, memory_type="nested"); w.tokenizer = P.load_exact_tokenizer(P.BASE_MODEL_DIR)
st = torch.load(P.CKPT_BLANK, map_location="cpu", weights_only=False); w.model.load_state_dict(st, strict=False); w.model.to(device)
data = extract_real(w, pairs, [12, 18, 22])
for m in w.mems: m.online_update = True
print(f"[extract] done {time.time()-t0:.0f}s", flush=True)

proj18 = P.KeyQueryProj(st, "memory_layer")
# reuse the override builder from the original main() source
msrc = inspect.getsource(P.main)
b = msrc.index("    def make_m_feat_override"); e = msrc.index("    part2_m_verify = {}")
exec(textwrap.dedent(msrc[b:e]), ns); make_ov = ns["make_m_feat_override"]

out = {}
for label, cm, cs, wc in [("orig_t1", "none", "post_feat", 1), ("ep8_causal_post_feat_t1", "ep8_content", "post_feat", 1),
                          ("ctx_w8_only", "none", "post_feat", 8), ("turn_causal_both_ctx_w8", "turn_content", "both", 8),
                          ("ep8_causal_both_ctx_w8", "ep8_content", "both", 8)]:
    ov = None if label == "orig_t1" else make_ov(proj18, cm, cs, wc)
    r = {}
    for nm, eps in (("1fact", ep1), ("8fact", ep8)):
        g = P.eval_m_value_readout(w.memory, data, 18, eps, feat_override=ov)["vs_written_val_at_ans_pre"]
        r[nm] = {d: g[d]["r1"] for d in ("TH->TH", "EN->EN", "TH->EN", "EN->TH")}
    out[label] = r
    print(f"[real L18 {label:26s}] 1f {r['1fact']} | 8f {r['8fact']}", flush=True)
    json.dump(out, open(ROOT / "ops" / "probe_l18_real.json", "w"), indent=1)
# L12 orig for reference (should match the earlier L12 numbers: nothing upstream)
g = P.eval_m_value_readout(w.extra_memories[12], data, 12, ep1)["vs_written_val_at_ans_pre"]
print("[real L12 orig_t1] 1f", {d: g[d]["r1"] for d in ("TH->TH", "EN->EN", "TH->EN", "EN->TH")}, flush=True)
print(f"PROBE_DONE {time.time()-t0:.0f}s", flush=True)
