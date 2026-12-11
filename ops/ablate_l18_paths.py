"""Does L18 recall come from the fast associative M or from consolidated slots? Gen40 with, after end_session,
L18 M zeroed (no fast read) or L18 slot_values zeroed (no long-term read)."""
import json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "xling_lab"))
import run_key_fix_probe as P
pairs = [json.loads(l) for l in open(P.PAIRS_FILE, encoding="utf-8")]
device = "mps" if torch.backends.mps.is_available() else "cpu"
cfg = P.ProjectConfig(base_model=str(P.BASE_MODEL_DIR), device=device, dtype=torch.float32, **P.VARIANTS["v9big"])
w = P.QwenMemoryWrapper(cfg=cfg, memory_type="nested"); w.tokenizer = P.load_exact_tokenizer(P.BASE_MODEL_DIR)
st = torch.load(P.CKPT_BLANK, map_location="cpu", weights_only=False); w.model.load_state_dict(st, strict=False); w.model.to(device)
orig_end = w.end_session
mods = {"L12": w.extra_memories[12], "L18": w.memory, "L22": w.extra_memories[22]}
out = {}
for name, layer, what in [("L18_M_zero", "L18", "M"), ("L18_slots_zero", "L18", "slots"), ("L12_slots_zero", "L12", "slots")]:
    def end(layer=layer, what=what):
        r = orig_end(); m = mods[layer]
        with torch.no_grad():
            if what == "M": m.M.zero_(); m.S.zero_()
            else: m.slot_values.zero_()
        return r
    w.end_session = end
    t0 = time.time(); r = P.run_part1b_end2end_generation(w, pairs, n_sample=40, seed=42)
    out[name] = {d: r[d]["alias_target_r1"] for d in ("TH->TH", "EN->EN", "TH->EN", "EN->TH")}
    print(f"[paths] {name}: {out[name]} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(ROOT / "ops" / "ablate_l18_paths.json", "w"), indent=1)
print("PATHS_DONE", flush=True)
