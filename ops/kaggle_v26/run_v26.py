# Kaggle T4x2 v26 = v25q config (from v21a, v22 flags off, SLOT_ATTN+NEG, CTX_NEVER 1.0) ablating SLOT_POS 0 vs 0.3. (old header: v23 (Claude+Carbon a11/a9 + Claude review): slot-side fixes. GPU0 v23a: sharp slot read (train=test) + ROUTER_BAL + SLOTK_ORTHO + YMED_READ.
# GPU1 v24: v23a + SLOT_ATTN (learned slot address) + SLOT_NEG (a15 fixes). (v23s/SLOT_CONF deferred.) INIT set below at push time (v22 winner, fallback v21a).
# fp16 + MEM_CKPT=16. From v19c s250 blank (kernel output of ltm-v19-semantic). Checks every 100. Only best+last ckpts kept (20GB /kaggle/working quota).
import os, subprocess, sys, time, glob, json
t0 = time.time()
code = (glob.glob("/kaggle/input/**/ltm-private-code/**/ltm_code.tgz", recursive=True) or glob.glob("/kaggle/input/**/ltm_code.tgz", recursive=True))[0]
INIT = "v21a/unified_nested_L18_v21a_blank.pt"   # e.g. v22a/unified_nested_L18_v22a_blank.pt
CK = glob.glob(f"/kaggle/input/**/{INIT}", recursive=True)[0]
print("code", code, "ckpt", CK, flush=True)
subprocess.run("pip install -q 'transformers>=5' accelerate flash-linear-attention 2>&1 | tail -2", shell=True)
os.makedirs("/kaggle/working/ltm", exist_ok=True)
subprocess.run(f"tar xzf {code} -C /kaggle/working/ltm", shell=True, check=True)
STEPS = int(os.environ.get("V23_STEPS", "250"))
runner = r'''
import os, sys, json, glob
os.chdir("/kaggle/working/ltm"); sys.path.insert(0, "/kaggle/working/ltm")
tag = sys.argv[1]; steps = int(sys.argv[2]); ck = sys.argv[3]
from train_v4 import train_v4
out = f"/kaggle/working/{tag}"
train_v4(tag, init_ckpt=ck, out_dir=out, steps=steps, eval_every=100, accum=8, lr=1.5e-4, log_path=f"{out}/train_log.json",
         mix_general=0.15, mix_personal=0.12, mix_assistant=0.05, mix_multifact=0.45,
         multifact_train="dataset/multifact_train_nearmiss.jsonl", multifact_test="dataset/multifact_test.jsonl",
         mix_mnc=0.25, mnc_train="dataset/mnc_train.jsonl", mnc_test="dataset/mnc_test.jsonl", mnc_n=24,
         check_n=8, chat_n=6, fusion_n=8, first_check=False, curriculum=False, lora_rank=16, lora_lr=1e-4,
         progress_every=25)
'''
open("/kaggle/working/runner.py", "w").write(runner)
base = {**os.environ, "LORA_RANK": "16", "LORA_LR": "1e-4", "LORA_START": "6", "CTX_KALIGN": "0.3", "CTX_KD": "0", "LAM_JEPA": "0.5",
        "TRAIN_DTYPE": "float16", "MEM_CKPT": "16", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "SEM_LAYER": "21",
        "SEM_WRITE": "pool", "SEM_RLS": "1", "MEM_ABSTAIN": "carbon", "CONF_LR": "2e-2", "CONF_BIAS": "0.5", "CONF_FEAT": "bounded",
        "NEVER_W": "3", "NEVER_HINGE_OFF": "1", "NT_CHECK": "20", "CTX_NEVER": "1.0", "PF_LOSS": "1", "HARD_NEG": "0.5",
        "SEM_BX": "", "L22_SILENCE": "0", "CONF_NINV": "0", "NEG_KAL": "0", "UL_FULL": "0", "NEG_KAL_WIDE": "0",
        "ROUTER_BAL": "1", "ROUTER_BAL_LR": "5e-3", "SLOT_TOPK": "2", "SLOT_TAU": "0.25", "SLOT_TEMP": "15", "YMED_READ": "0.5", "SLOTK_ORTHO": "2.0",
        "NEARMISS_P": "0", "NEARMISS_Q_P": "0", "SLOT_CONF": "0", "SLOT_ATTN": "64", "SLOT_NEG": "2.0", "SLOT_NEG_M": "0.15", "SLOT_CONV": "0"}
jobs = {"v26a": ("0", {"SLOT_POS": "0"}), "v26b": ("1", {"SLOT_POS": "0.3"})}
procs = {}
for tag, (gpu, extra) in jobs.items():
    os.makedirs(f"/kaggle/working/{tag}", exist_ok=True)
    env = {**base, **extra, "CUDA_VISIBLE_DEVICES": gpu}
    procs[tag] = subprocess.Popen([sys.executable, "/kaggle/working/runner.py", tag, str(STEPS), CK], env=env,
                                  stdout=open(f"/kaggle/working/{tag}/run.log", "w"), stderr=subprocess.STDOUT)
    print("started", tag, "gpu", gpu, extra, flush=True)
while any(p.poll() is None for p in procs.values()):
    time.sleep(600)
    for tag in procs:
        L = open(f"/kaggle/working/{tag}/run.log").read().splitlines()
        steps_ = [l for l in L if l.startswith('{"step"')]; checks = [l for l in L if l.startswith("CHECK")]
        print(f"[{(time.time()-t0)/3600:.2f}h] {tag} last:", steps_[-1][:200] if steps_ else "-", "| checks:", len(checks),
              "| OOM:", sum("OOM skip" in l for l in L), flush=True)
    subprocess.run("df -h /kaggle/working | tail -1", shell=True)
for tag, p in procs.items():
    print(tag, "exit", p.returncode, flush=True)
    L = open(f"/kaggle/working/{tag}/run.log").read().splitlines()
    for l in L:
        if l.startswith("CHECK") or "Traceback" in l or "Error" in l:
            print(tag, l[:2000], flush=True)
    for f in glob.glob(f"/kaggle/working/{tag}/*_mem.pt"):
        os.remove(f)
subprocess.run("df -h /kaggle/working | tail -1; du -sh /kaggle/working/*", shell=True)
print("ALL_DONE", round(time.time() - t0), flush=True)
