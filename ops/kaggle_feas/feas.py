# Kaggle T4 feasibility: 10 training steps of v20c-style training from v18 ckpt; reports s/step, OOM skips, peak memory.
import os, subprocess, sys, time, glob, json
t0 = time.time()
_hits = glob.glob("/kaggle/input/**/ltm-private-code/**/ltm_code.tgz", recursive=True) or glob.glob("/kaggle/input/**/ltm_code.tgz", recursive=True)
CK = glob.glob("/kaggle/input/**/v18_s100_blank.pt", recursive=True)[0]
print("input tree:", [p for p in glob.glob("/kaggle/input/**", recursive=True)][:20], flush=True)
DS = os.path.dirname(_hits[0])
print("dataset dir", DS, os.listdir(DS), flush=True)
subprocess.run("pip install -q 'transformers>=5' accelerate flash-linear-attention 2>&1 | tail -3", shell=True)
os.makedirs("/kaggle/working/ltm", exist_ok=True)
subprocess.run(f"tar xzf {DS}/ltm_code.tgz -C /kaggle/working/ltm", shell=True, check=True)
os.chdir("/kaggle/working/ltm"); sys.path.insert(0, "/kaggle/working/ltm")
_t = open("train_v4.py").read()   # package predates the TRAIN_DTYPE switch: patch it in
_t = _t.replace('cfg = ProjectConfig(dtype=torch.bfloat16, **variant_options(variant))',
                'cfg = ProjectConfig(dtype=getattr(torch, os.environ.get("TRAIN_DTYPE", "bfloat16")), **variant_options(variant))')
open("train_v4.py", "w").write(_t)
os.environ.update({"LORA_RANK": "16", "LORA_LR": "1e-4", "LORA_START": "6", "CTX_KALIGN": "0.3", "MEM_ABSTAIN": "carbon",
                   "CTX_NEVER": "0.4", "PF_LOSS": "1", "WGATE_SPARSE": "1", "HARD_NEG": "0.5", "CTX_KD": "0", "LAM_JEPA": "0.5",
                   "TRAIN_DTYPE": os.environ.get("TRAIN_DTYPE", "float16"), "MEM_CKPT": "16", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
import torch
print("torch", torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
import train_nested  # noqa
from train_v4 import train_v4
try:
    train_v4("v20c", init_ckpt=CK, out_dir="/kaggle/working/out", steps=25, eval_every=100000, accum=8,
             lr=1.5e-4, log_path="/kaggle/working/feas_log.json",
             mix_general=0.15, mix_personal=0.12, mix_assistant=0.05, mix_multifact=0.45,
             multifact_train="dataset/multifact_train.jsonl", multifact_test="dataset/multifact_test.jsonl",
             mix_mnc=0.25, mnc_train="dataset/mnc_train.jsonl", mnc_test="dataset/mnc_test.jsonl", mnc_n=24,
             check_n=8, chat_n=6, fusion_n=8, first_check=False, curriculum=False, lora_rank=16, lora_lr=1e-4)
except Exception as e:
    import traceback; traceback.print_exc()
subprocess.run("df -h /kaggle/working | tail -1; du -sh /kaggle/working/* 2>/dev/null", shell=True)
import shutil; shutil.rmtree("/kaggle/working/out", ignore_errors=True)   # keep the 20GB output quota free
print("PEAK_MEM_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2), "TOTAL_SEC", round(time.time() - t0), flush=True)
