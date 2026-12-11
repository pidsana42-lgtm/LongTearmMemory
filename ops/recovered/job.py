"""v9big on Modal: bigger M (d_mem 768) at layers 12+18+22, init from v8, full v8 data mix + JEPA, STEPS x ACCUM.
Preemption-safe: every check (EVAL_EVERY steps) saves _last/_blank into the Volume /vol/a<attempt>/ and commits it;
a restarted container resumes from the newest _last with the remaining steps. Memory deltas also go to the public
v9big-wip repo (user made wip repos public 2026-11-30). Final eval = same tests as v5b..v8mh."""
import glob, json, os, subprocess, sys, time
import modal
t0 = time.time()
tok = os.environ.pop("HF_TOKEN_IN", "")
os.makedirs(os.path.expanduser("~/.cache/huggingface"), exist_ok=True)
open(os.path.expanduser("~/.cache/huggingface/token"), "w").write(tok); os.environ["HF_TOKEN"] = tok; del tok
import torch
from huggingface_hub import HfApi, hf_hub_download
api, TAG = HfApi(), "v9big"
REPO = f"Jommarn/Qwen3.5-0.8B-NestedMemory-{TAG}-wip"
vol = modal.Volume.from_name("ltm-v9big", create_if_missing=True)
os.makedirs("/root/ltm", exist_ok=True)
subprocess.run("tar xzf /root/pkg/ltm_v9big.tgz -C /root/ltm", shell=True, check=True)
os.chdir("/root/ltm"); sys.path.insert(0, "/root/ltm")
os.environ.setdefault("LAM_JEPA", "0.5")
STEPS, ACCUM, EVERY = int(os.environ["STEPS"]), int(os.environ["ACCUM"]), int(os.environ["EVAL_EVERY"])
try:
    api.create_repo(REPO, private=False, exist_ok=True)
except Exception as e:
    print("[hf] create_repo failed", type(e).__name__, flush=True)

def mem_only(p):
    sd = torch.load(p, map_location="cpu")
    q = p[:-3] + "_mem.pt"
    torch.save({k: v for k, v in sd.items() if not k.startswith(("model.", "lm_head"))}, q + ".tmp"); os.replace(q + ".tmp", q)
    return q

def push(p, dest):
    for a in range(3):
        try:
            api.upload_file(path_or_fileobj=p, path_in_repo=dest, repo_id=REPO); print("[push] ok", dest, flush=True); return
        except Exception as e:
            print(f"[push] FAILED try {a + 1}/3", dest, type(e).__name__, str(e)[:300], flush=True); time.sleep(20 * (a + 1))

# ---- resume state from the volume
done = 0
prev = sorted(glob.glob("/vol/a*/train_log.json"))
for lp in prev:
    lg = json.load(open(lp)); done += max([c["step"] for c in lg.get("checks", [])] or [0])
attempt = len(glob.glob("/vol/a*")) + 1
adir = f"/vol/a{attempt}"; os.makedirs(adir, exist_ok=True)
lasts = sorted(glob.glob("/vol/a*/unified_nested_L18_v9big_last.pt"), key=os.path.getmtime)
if lasts:
    init = lasts[-1]
else:
    base = torch.load(hf_hub_download("Jommarn/Qwen3.5-0.8B-NestedMemory-v5b", "unified_nested_L18_v5b_blank.pt", local_dir="/root/init"), map_location="cpu")
    base = {k: v for k, v in base.items() if k.startswith(("model.", "lm_head"))}
    base.update(torch.load("/root/pkg/init_from_v8_mem.pt", map_location="cpu"))
    init = "/root/init/merged_init.pt"; torch.save(base, init); del base
left = STEPS - done
print(f"setup {time.time() - t0:.0f}s {torch.cuda.get_device_name(0)} attempt={attempt} done={done} left={left} init={init}", flush=True)

import train_nested
from train_v4 import train_v4
def commit():
    vol.commit()
    for f in ("unified_nested_L18_v9big_last.pt", "unified_nested_L18_v9big_blank.pt"):
        p = f"{adir}/{f}"
        if os.path.exists(p) and os.path.getmtime(p) > time.time() - 600:
            push(mem_only(p), f"ckpt/a{attempt}/{os.path.basename(p)[:-3]}_mem.pt")
    vol.commit()
    push(f"{adir}/train_log.json", f"results/train_log_v9big_a{attempt}.json")
if left > 0:
    train_v4(TAG, init_ckpt=init, out_dir=adir, steps=left, eval_every=EVERY, accum=ACCUM, lr=float(os.environ.get("LR", 1.5e-4)),
             log_path=f"{adir}/train_log.json", commit=commit,
             mix_general=0.15, mix_personal=0.12, mix_assistant=0.05, mix_multifact=0.45,
             multifact_train="dataset/multifact_train.jsonl", multifact_test="dataset/multifact_test.jsonl",
             mix_mnc=0.25, mnc_train="dataset/mnc_train.jsonl", mnc_test="dataset/mnc_test.jsonl", mnc_n=24,
             check_n=8, chat_n=6, fusion_n=8, first_check=False, curriculum=False,
             progress=lambda: (vol.commit(), print("[progress]", flush=True)), progress_every=50)
    vol.commit()
print(f"[train] done {time.time() - t0:.0f}s", flush=True)

# ---- final eval on the best check over all attempts
bestp, bests = None, float("-inf")
for lp in sorted(glob.glob("/vol/a*/train_log.json")):
    lg = json.load(open(lp)); b = max([c["score"] for c in lg.get("checks", [])] or [float("-inf")])
    p = os.path.join(os.path.dirname(lp), "unified_nested_L18_v9big_blank.pt")
    if b > bests and os.path.exists(p):
        bestp, bests = p, b
print("final eval on", bestp, bests, flush=True)
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
import train_v4 as T
from personal_facts import ValuePools
from multifact import load_multifact, capacity_check, natural_probe_check
from eval_fusion_mem import select, run_fusion_mem
from eval_mnc import run_mnc
out = {"best_ckpt": bestp, "best_score": bests}
def save():
    json.dump(out, open("/vol/eval_v9big.json", "w"), ensure_ascii=False, indent=2); vol.commit(); push("/vol/eval_v9big.json", "results/eval_v9big.json")
cfg = ProjectConfig(dtype=torch.bfloat16, **train_nested.variant_options(TAG))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, bestp); w.model.eval()
r = capacity_check(w, load_multifact("dataset/multifact_test.jsonl"), n_per_bucket=40, seed=4242)
r.update(natural_probe_check(w))
sm, rows = run_mnc(w, [json.loads(l) for l in open("dataset/mnc_test.jsonl")][:150], "memory", log=None)
r.update({f"mnc_{k}": v for k, v in sm.items()})
print(f"[eval] {TAG}", json.dumps({k: v for k, v in r.items() if not k.endswith(("samples", "rows"))}), flush=True)
out[TAG] = r; save()
h = T.heldout_check(w, T.Pools("test"), n=60, seed=4242, V=ValuePools("test"), assistant=True); h.pop("samples", None)
r["heldout"] = h; print("[eval] heldout", json.dumps(h), flush=True); save()
r["chat"] = T.chat_check(w, n=40); print("[eval] chat", json.dumps(r["chat"]), flush=True); save()
s, rows = run_fusion_mem(w, select("dataset/fusion_test_all.jsonl", n=60))
r["fusion_mem"] = s; print("[eval] fusion_mem", json.dumps(s), flush=True); save()
print(f"EVAL_DONE {time.time() - t0:.0f}s", flush=True)
