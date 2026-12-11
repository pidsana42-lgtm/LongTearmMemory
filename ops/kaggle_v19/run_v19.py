# Kaggle T4x2: v19c (Gemini Carbon semantic write: pooled topic key + RLS) on GPU0, v19m (Claude: deep t-1 key, Muon) on GPU1.
# fp16 + MEM_CKPT=16. From v18 a1 best. Checks every 100. Only best+last ckpts kept (20GB /kaggle/working quota).
import os, subprocess, sys, time, glob, json
t0 = time.time()
code = (glob.glob("/kaggle/input/**/ltm-private-code/**/ltm_code.tgz", recursive=True) or glob.glob("/kaggle/input/**/ltm_code.tgz", recursive=True))[0]
CK = glob.glob("/kaggle/input/**/v18_s100_blank.pt", recursive=True)[0]
print("code", code, "ckpt", CK, flush=True)
subprocess.run("pip install -q 'transformers>=5' accelerate flash-linear-attention 2>&1 | tail -2", shell=True)
os.makedirs("/kaggle/working/ltm", exist_ok=True)
subprocess.run(f"tar xzf {code} -C /kaggle/working/ltm", shell=True, check=True)
STEPS = int(os.environ.get("V19_STEPS", "250"))
runner = r'''
import os, sys, json, glob
os.chdir("/kaggle/working/ltm"); sys.path.insert(0, "/kaggle/working/ltm")
tag = sys.argv[1]; steps = int(sys.argv[2]); ck = sys.argv[3]
from train_v4 import train_v4
out = f"/kaggle/working/{tag}"
train_v4(tag, init_ckpt=ck, out_dir=out, steps=steps, eval_every=100, accum=8, lr=1.5e-4, log_path=f"{out}/train_log.json",
         mix_general=0.15, mix_personal=0.12, mix_assistant=0.05, mix_multifact=0.45,
         multifact_train="dataset/multifact_train.jsonl", multifact_test="dataset/multifact_test.jsonl",
         mix_mnc=0.25, mnc_train="dataset/mnc_train.jsonl", mnc_test="dataset/mnc_test.jsonl", mnc_n=24,
         check_n=8, chat_n=6, fusion_n=8, first_check=False, curriculum=False, lora_rank=16, lora_lr=1e-4,
         progress_every=25)
'''
open("/kaggle/working/runner.py", "w").write(runner)
base = {**os.environ, "LORA_RANK": "16", "LORA_LR": "1e-4", "LORA_START": "6", "CTX_KALIGN": "0.3", "CTX_KD": "0", "LAM_JEPA": "0.5",
        "TRAIN_DTYPE": "float16", "MEM_CKPT": "16", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "SEM_LAYER": "21"}
jobs = {"v19c": ("0", {"SEM_WRITE": "pool", "SEM_RLS": "1"}), "v19m": ("1", {"SEM_WRITE": "single", "SEM_RLS": "0"})}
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
