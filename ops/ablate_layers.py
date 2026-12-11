"""Which memory layer actually carries recall in v9big? End-to-end Gen40 (same sample as key_fix_probe)
with each memory layer turned into identity (no write, no read) one at a time, plus all-off."""
import json, sys, time, types
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "xling_lab"))
import run_key_fix_probe as P

pairs = [json.loads(l) for l in open(P.PAIRS_FILE, encoding="utf-8")]
device = "mps" if torch.backends.mps.is_available() else "cpu"
cfg = P.ProjectConfig(base_model=str(P.BASE_MODEL_DIR), device=device, dtype=torch.float32, **P.VARIANTS["v9big"])
w = P.QwenMemoryWrapper(cfg=cfg, memory_type="nested")
w.tokenizer = P.load_exact_tokenizer(P.BASE_MODEL_DIR)
st = torch.load(P.CKPT_BLANK, map_location="cpu", weights_only=False)
print("load", w.model.load_state_dict(st, strict=False).unexpected_keys[:3], flush=True)
w.model.to(device)

mods = {"L12": w.extra_memories[12], "L18": w.memory, "L22": w.extra_memories[22]}
orig_fwd = {k: m.forward for k, m in mods.items()}
def set_off(off):
    for k, m in mods.items():
        m.forward = (lambda x, *a, **kw: x) if k in off else orig_fwd[k]

out = {}
for name, off in [("all_on", []), ("off_L12", ["L12"]), ("off_L18", ["L18"]), ("off_L22", ["L22"]), ("all_off", ["L12", "L18", "L22"])]:
    t0 = time.time(); set_off(off)
    r = P.run_part1b_end2end_generation(w, pairs, n_sample=40, seed=42)
    out[name] = {d: r[d]["alias_target_r1"] for d in ("TH->TH", "EN->EN", "TH->EN", "EN->TH")}
    out[name]["any_cross"] = round(0.5 * (r["TH->EN"]["any_lang_r1"] + r["EN->TH"]["any_lang_r1"]), 4)
    print(f"[ablate] {name}: {out[name]}  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(ROOT / "ops" / "ablate_layers.json", "w"), indent=1)
print("ABLATE_DONE", flush=True)
