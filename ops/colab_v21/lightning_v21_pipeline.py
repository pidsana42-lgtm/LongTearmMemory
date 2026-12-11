#!/usr/bin/env python3
"""Remote Lightning Studio L4 pipeline for v2.1 (v21a + v21b warm-started from v2b_s160_best.pt, native bf16 + fla)."""
import glob
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
BASE = os.path.expanduser("~/v21_work")
OUT = f"{BASE}/out"
LTM = f"{BASE}/ltm"
os.makedirs(OUT, exist_ok=True)
os.makedirs(LTM, exist_ok=True)
LOG_F = open(f"{BASE}/pipeline.log", "a", buffering=1)


def log(msg: str) -> None:
    line = f"[{(time.time() - T0) / 60:6.1f}m] {msg}"
    print(line, flush=True)
    LOG_F.write(line + "\n")


def run_cmd(cmd, cwd=LTM, env_extra=None, log_path=None):
    env = {**os.environ, **(env_extra or {})}
    if log_path:
        with open(log_path, "w", buffering=1) as fh:
            p = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    else:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=LOG_F, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = "\n".join(open(log_path).read().splitlines()[-30:]) if (log_path and os.path.exists(log_path)) else ""
        log(f"ERROR rc={p.returncode} cmd={cmd}\n{tail}")
        raise RuntimeError(f"Command failed rc={p.returncode}: {cmd}")


try:
    import torch
    gpu_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_ok else "CPU"
    cap = torch.cuda.get_device_capability(0) if gpu_ok else (0, 0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if gpu_ok else 0.0
    log(f"Lightning GPU: {gpu_name} (SM={cap[0]}.{cap[1]}, VRAM={vram_gb:.2f} GB, py={sys.executable})")
    if cap[0] < 8:
        raise RuntimeError(f"WRONG_GPU: {gpu_name} SM={cap} < 8")

    log("Stage 0: unpacking ltm_colab_v21.tgz & installing transformers>=5 + flash-linear-attention...")
    subprocess.run(f"tar xzf {BASE}/ltm_colab_v21.tgz -C {LTM}", shell=True, check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "transformers>=5", "accelerate", "huggingface_hub", "flash-linear-attention"],
        check=False, stdout=LOG_F, stderr=subprocess.STDOUT,
    )

    from huggingface_hub import hf_hub_download
    os.makedirs(f"{BASE}/hf_ckpts", exist_ok=True)
    ck_v2b = hf_hub_download("Jommarn/ltm-ckpts-public", "v2b/v2b_s160_best.pt", local_dir=f"{BASE}/hf_ckpts")
    log(f"Downloaded warm-start ckpt v2b_s160_best.pt ({os.path.getsize(ck_v2b)/1e9:.2f} GB)")
    open(f"{BASE}/STAGE0_DONE", "w").write("ok")

    runner_py = f"{BASE}/run_v21_arm.py"
    open(runner_py, "w").write(f"""import os, sys
os.chdir({LTM!r}); sys.path.insert(0, {LTM!r})
arm, steps, ck, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
from train_v4 import train_v4
mf_tr = "dataset/multifact_train_v8_nearmiss.jsonl" if os.path.exists("dataset/multifact_train_v8_nearmiss.jsonl") else "dataset/multifact_train.jsonl"
mf_te = "dataset/multifact_test_paper233.jsonl" if os.path.exists("dataset/multifact_test_paper233.jsonl") else "dataset/multifact_test.jsonl"
train_v4(arm, init_ckpt=ck, out_dir=out, steps=steps, eval_every=max(1, steps // 2), accum=8, lr=1.0e-4,
         log_path=f"{{out}}/train_log.json", mix_general=0.15, mix_personal=0.10, mix_assistant=0.05,
         mix_multifact=0.50, multifact_train=mf_tr, multifact_test=mf_te,
         mix_mnc=0.20, mnc_train="dataset/mnc_train.jsonl", mnc_test="dataset/mnc_test.jsonl", mnc_n=24,
         check_n=8, chat_n=6, fusion_n=8, first_check=False, curriculum=False,
         lora_rank=16, lora_lr=7e-5, progress_every=20)
""")

    steps = int(os.environ.get("V21_STEPS", "160"))
    BASE_ENV = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TRAIN_DTYPE": "bfloat16",
        "MEM_CKPT": "16",
        "LORA_RANK": "16",
        "LORA_LR": "7e-5",
        "LORA_START": "6",
        "CTX_KALIGN": "0.3",
        "CTX_KD": "0",
        "LAM_JEPA": "0.5",
        "SEM_LAYER": "21",
        "SEM_WRITE": "pool",
        "SEM_RLS": "1",
        "SEM_BX": "x",
        "MEM_ABSTAIN": "carbon",
        "CONF_LR": "2e-2",
        "CONF_BIAS": "0.5",
        "CONF_FEAT": "bounded",
        "CONF_NINV": "0",
        "CTX_NEVER": "0.40",
        "NEVER_W": "0.6",
        "NEVER_HINGE_OFF": "1",
        "PF_LOSS": "1",
        "NT_CHECK": "20",
        "RESTATE": "1",
        "PF_VSLOT": "1",
        "TWIN_NEVER": "1.0",
        "ROUTE_REF": "1",
        "ROUTE_TWIN_ALL": "1",
        "ROUTE_TAIL_ALL": "1",
        "TWIN_N": "1",
        "L18_SLOTS_PER_EXP": "1024",
        "SLOT_VAL_DIM": "256",
        "SLOT_VAL_L18_ONLY": "1",
        "MEM_EXTRA_LAYERS": "12",
        "SLOT_CENTER": "1",
        "ROUTER_BAL": "1",
        "ROUTER_BAL_LR": "5e-3",
        "SLOT_LS": "1",
        "SLOT_TOPK": "2",
        "SLOT_TAU": "0.25",
        "SLOT_TEMP": "15",
        "SLOT_MASK_EMPTY": "1",
        "SLOT_CONF": "1",
        "STRENGTH_REFRESH": "1",
        "RLS_ZCA": "1",
        "YMED_READ": "0.5",
        "SLOTK_ORTHO": "1.0",
        "M_HANDOFF_P": "0.60",
        "M_HANDOFF_DAYS": "45.0",
        "LONG_EP_PROB": "0.75",
        "LONG_EP_MIN": "12",
        "LONG_EP_MAX": "72",
        "TBTT_SESS": "4",
        "QA_MAX_ITEMS": "8",
        "SLOT_CONF_MARGIN": "1",
        "CONF_NO_CUMMAX": "1",
        "PF_PAIR_MARGIN": "0.35",
        "SLOT_WRITE_TOPK": "1",
        "SLOT_POS": "0.2",
        "SLOT_NEG": "0.3",
    }

    arms = [
        ("v21a", {**BASE_ENV, "EP_CONSOL_TOPK": "24", "SLOT_LS_LAM": "0.5", "CONF_X_OFF": "0"}),
        ("v21b", {**BASE_ENV, "EP_CONSOL_TOPK": "16", "SLOT_LS_LAM": "0.8", "CONF_X_OFF": "1"}),
    ]

    for arm, arm_env in arms:
        arm_dir = f"{OUT}/{arm}"
        gate_dir = f"{OUT}/gate_{arm}"
        os.makedirs(arm_dir, exist_ok=True)
        os.makedirs(gate_dir, exist_ok=True)
        log(f"Training {arm} ({steps} steps, bf16+fla, EP_CONSOL_TOPK={arm_env['EP_CONSOL_TOPK']}, CONF_X_OFF={arm_env['CONF_X_OFF']})...")
        run_cmd([sys.executable, runner_py, arm, str(steps), ck_v2b, arm_dir], env_extra=arm_env, log_path=f"{arm_dir}/train.log")

        blanks = sorted(glob.glob(f"{arm_dir}/*_blank.pt"))
        lasts = sorted(glob.glob(f"{arm_dir}/*_last.pt"))
        assert blanks or lasts, f"NO_CHECKPOINT for {arm}"
        best_ck = (blanks or lasts)[0]
        log(f"Running Gate Eval on {arm} ({best_ck})...")
        run_cmd([sys.executable, "ops/evals/v2_post_gate_eval.py", best_ck, arm, gate_dir, f"{arm}_best"],
                env_extra=arm_env, log_path=f"{gate_dir}/gate_{arm}.log")
        shutil.copy2(best_ck, f"{OUT}/{arm}_best.pt")
        subprocess.run(
            f"tar czf {OUT}/{arm}_metrics.tgz -C {OUT} gate_{arm} {arm}/train_log.json {arm}/train.log",
            shell=True, check=True,
        )
        open(f"{BASE}/{arm.upper()}_DONE", "w").write("ok")
        log(f"{arm} COMPLETE -> {OUT}/{arm}_best.pt & {arm}_metrics.tgz ready!")

    open(f"{BASE}/ALL_DONE", "w").write("ok")
    log("ALL_DONE! Both v21a and v21b finished training and Gate Eval.")
except Exception as e:
    import traceback
    tb = traceback.format_exc()
    log(f"PIPELINE FAILED: {e}\n{tb}")
    open(f"{BASE}/PIPELINE_FAILED", "w").write(tb)
    sys.exit(1)
