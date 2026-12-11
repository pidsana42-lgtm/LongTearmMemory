#!/usr/bin/env python3
"""Remote Colab L4 pipeline for v21c (+100 steps from v21c_s172_best.pt -> s272, relaxed abstain margin + Gate Eval)."""
import glob
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
OUT = "/content/out"
LTM = "/content/ltm"
os.makedirs(OUT, exist_ok=True)
os.makedirs(LTM, exist_ok=True)
LOG_F = open("/content/pipeline.log", "w", buffering=1)


def log(msg: str) -> None:
    line = f"[{(time.time() - T0) / 60:6.1f}m] {msg}"
    print(line, flush=True)
    LOG_F.write(line + "\n")


try:
    import torch
    gpu_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_ok else "CPU"
    cap = torch.cuda.get_device_capability(0) if gpu_ok else (0, 0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if gpu_ok else 0.0
    log(f"Colab GPU: {gpu_name} (SM={cap[0]}.{cap[1]}, VRAM={vram_gb:.2f} GB)")
    if cap[0] < 7:
        raise RuntimeError(f"WRONG_GPU: {gpu_name} SM={cap} < 7")
    train_dtype = "bfloat16" if cap[0] >= 8 else "float16"

    log("Stage 0: unpacking /content/ltm_colab_v21.tgz & installing packages...")
    subprocess.run(f"tar xzf /content/ltm_colab_v21.tgz -C {LTM}", shell=True, check=True)
    pkgs = "'transformers>=5' accelerate huggingface_hub" + (" flash-linear-attention" if cap[0] >= 8 else "")
    subprocess.run(
        f"pip install -q {pkgs}",
        shell=True, check=False, stdout=LOG_F, stderr=subprocess.STDOUT,
    )

    from huggingface_hub import hf_hub_download
    os.makedirs("/content/hf_ckpts", exist_ok=True)
    ck_init = hf_hub_download("Jommarn/ltm-ckpts-public", "v2_1c/v21c_s172_best.pt", local_dir="/content/hf_ckpts")
    log(f"Downloaded warm-start ckpt v21c_s172_best.pt ({os.path.getsize(ck_init)/1e9:.2f} GB)")
    open("/content/STAGE0_DONE", "w").write("ok")

    runner_py = "/content/run_v21c_arm.py"
    open(runner_py, "w").write("""import os, sys
os.chdir("/content/ltm"); sys.path.insert(0, "/content/ltm")
arm, steps, ck, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
from train_v4 import train_v4
mf_tr = "dataset/multifact_train_v8_nearmiss.jsonl" if os.path.exists("dataset/multifact_train_v8_nearmiss.jsonl") else "dataset/multifact_train_nearmiss.jsonl"
mf_te = "dataset/multifact_test_paper233.jsonl" if os.path.exists("dataset/multifact_test_paper233.jsonl") else "dataset/multifact_test.jsonl"
train_v4(arm, init_ckpt=ck, out_dir=out, steps=steps, eval_every=25, accum=8, lr=1.0e-4,
         log_path=f"{out}/train_log.json", mix_general=0.15, mix_personal=0.10, mix_assistant=0.05,
         mix_multifact=0.50, multifact_train=mf_tr, multifact_test=mf_te,
         mix_mnc=0.20, mnc_train="dataset/mnc_train.jsonl", mnc_test="dataset/mnc_test.jsonl", mnc_n=24,
         check_n=8, chat_n=6, fusion_n=8, first_check=False, curriculum=False,
         lora_rank=16, lora_lr=7e-5, progress_every=20)
""")

    env = {
        **os.environ,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TRAIN_DTYPE": train_dtype, "MEM_CKPT": "16",
        "LORA_RANK": "16", "LORA_LR": "7e-5", "LORA_START": "6",
        "CTX_KALIGN": "0.3", "CTX_KD": "0", "LAM_JEPA": "0.5",
        "SEM_LAYER": "21", "SEM_WRITE": "pool", "SEM_RLS": "1", "SEM_BX": "x",
        "MEM_ABSTAIN": "carbon", "CONF_LR": "2e-2", "CONF_BIAS": "0.5", "CONF_FEAT": "bounded", "CONF_NINV": "0",
        "CTX_NEVER": "0.30", "NEVER_W": "0.45", "NEVER_HINGE_OFF": "1", "PF_LOSS": "1", "NT_CHECK": "20",
        "RESTATE": "1", "PF_VSLOT": "1", "TWIN_NEVER": "1.0", "ROUTE_REF": "1", "ROUTE_TWIN_ALL": "1", "ROUTE_TAIL_ALL": "1", "TWIN_N": "1",
        "L18_SLOTS_PER_EXP": "1024", "SLOT_VAL_DIM": "256", "SLOT_VAL_L18_ONLY": "1", "MEM_EXTRA_LAYERS": "12",
        "SLOT_CENTER": "1", "ROUTER_BAL": "1", "ROUTER_BAL_LR": "5e-3", "SLOT_LS": "1",
        "SLOT_TOPK": "2", "SLOT_WRITE_TOPK": "2", "EP_CONSOL_TOPK": "0", "SLOT_LS_LAM": "0.15",
        "SLOT_TAU": "0.25", "SLOT_TEMP": "15", "SLOT_MASK_EMPTY": "1", "SLOT_CONF": "1",
        "STRENGTH_REFRESH": "1", "RLS_ZCA": "1", "YMED_READ": "0.5", "SLOTK_ORTHO": "1.0",
        "M_HANDOFF_P": "0.60", "M_HANDOFF_DAYS": "45.0",
        "LONG_EP_PROB": "0.75", "LONG_EP_MIN": "12", "LONG_EP_MAX": "72", "TBTT_SESS": "4", "QA_MAX_ITEMS": "8",
        "SLOT_CONF_MARGIN": "1", "CONF_NO_CUMMAX": "1", "PF_PAIR_MARGIN": "0.22", "CONF_X_OFF": "0",
        "SLOT_POS": "0.2", "SLOT_NEG": "0.3",
    }

    arm_dir = f"{OUT}/v21c_100"
    gate_dir = f"{OUT}/gate_v21c_100"
    os.makedirs(arm_dir, exist_ok=True)
    os.makedirs(gate_dir, exist_ok=True)

    log("Stage 1: Training v21c (+100 steps from v21c_s172_best.pt -> s272, bf16+fla, relaxed abstain margin)...")
    with open(f"{arm_dir}/train.log", "w", buffering=1) as fh:
        p = subprocess.run([sys.executable, runner_py, "v21a", "100", ck_init, arm_dir],
                           cwd=LTM, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"v21c train rc={p.returncode}")

    blanks = sorted(glob.glob(f"{arm_dir}/*_blank.pt")) or sorted(glob.glob(f"{arm_dir}/*_last.pt"))
    best_ck = blanks[0]
    log(f"Stage 2: Running Gate Eval on {best_ck}...")
    with open(f"{gate_dir}/gate_v21c_s272.log", "w", buffering=1) as fh:
        p2 = subprocess.run([sys.executable, "ops/evals/v2_post_gate_eval.py", best_ck, "v21a", gate_dir, "v21c_s272"],
                            cwd=LTM, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if p2.returncode != 0:
        raise RuntimeError(f"v21c gate rc={p2.returncode}")

    shutil.copy2(best_ck, f"{OUT}/v21c_s272_best.pt")
    subprocess.run(f"tar czf {OUT}/v21c_s272_metrics.tgz -C {OUT} gate_v21c_100 v21c_100/train_log.json v21c_100/train.log",
                   shell=True, check=True)
    open("/content/V21C_DONE", "w").write("ok")
    log("ALL_DONE -> /content/out/v21c_s272_best.pt & v21c_s272_metrics.tgz ready!")
except Exception as e:
    import traceback
    tb = traceback.format_exc()
    log(f"PIPELINE_FAILED: {e}\n{tb}")
    open("/content/PIPELINE_FAILED", "w").write(tb)
    sys.exit(1)
