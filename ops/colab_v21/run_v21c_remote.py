#!/usr/bin/env python3
"""Remote Lightning L4 runner for v21c: FULL-WRITE v2b (EP_CONSOL_TOPK=0, SLOT_WRITE_TOPK=2, SLOT_LS_LAM=0.15)
+ v2.1 abstain & length-skew fixes (SLOT_CONF_MARGIN=1, CONF_NO_CUMMAX=1, PF_PAIR_MARGIN=0.35, LONG_EP_MAX=72, TBTT_SESS=4, SLOT_POS=0.2, SLOT_NEG=0.3).
Runs 100 steps + Gate Eval (~2.8-3.0h) to fit cleanly within remaining Lightning credits.
"""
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
LOG = open(f"{BASE}/pipeline_v21c.log", "w", buffering=1)


def log(m: str) -> None:
    s = f"[{(time.time() - T0) / 60:6.1f}m] {m}"
    print(s, flush=True)
    LOG.write(s + "\n")


try:
    ck_v2b = f"{BASE}/hf_ckpts/v2b/v2b_s160_best.pt"
    env = {
        **os.environ,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TRAIN_DTYPE": "bfloat16", "MEM_CKPT": "16",
        "LORA_RANK": "16", "LORA_LR": "7e-5", "LORA_START": "6",
        "CTX_KALIGN": "0.3", "CTX_KD": "0", "LAM_JEPA": "0.5",
        "SEM_LAYER": "21", "SEM_WRITE": "pool", "SEM_RLS": "1", "SEM_BX": "x",
        "MEM_ABSTAIN": "carbon", "CONF_LR": "2e-2", "CONF_BIAS": "0.5", "CONF_FEAT": "bounded", "CONF_NINV": "0",
        "CTX_NEVER": "0.40", "NEVER_W": "0.6", "NEVER_HINGE_OFF": "1", "PF_LOSS": "1", "NT_CHECK": "20",
        "RESTATE": "1", "PF_VSLOT": "1", "TWIN_NEVER": "1.0", "ROUTE_REF": "1", "ROUTE_TWIN_ALL": "1", "ROUTE_TAIL_ALL": "1", "TWIN_N": "1",
        "L18_SLOTS_PER_EXP": "1024", "SLOT_VAL_DIM": "256", "SLOT_VAL_L18_ONLY": "1", "MEM_EXTRA_LAYERS": "12",
        "SLOT_CENTER": "1", "ROUTER_BAL": "1", "ROUTER_BAL_LR": "5e-3", "SLOT_LS": "1",
        "SLOT_TOPK": "2", "SLOT_WRITE_TOPK": "2", "EP_CONSOL_TOPK": "0", "SLOT_LS_LAM": "0.15",
        "SLOT_TAU": "0.25", "SLOT_TEMP": "15", "SLOT_MASK_EMPTY": "1", "SLOT_CONF": "1",
        "STRENGTH_REFRESH": "1", "RLS_ZCA": "1", "YMED_READ": "0.5", "SLOTK_ORTHO": "1.0",
        "M_HANDOFF_P": "0.60", "M_HANDOFF_DAYS": "45.0",
        "LONG_EP_PROB": "0.75", "LONG_EP_MIN": "12", "LONG_EP_MAX": "72", "TBTT_SESS": "4", "QA_MAX_ITEMS": "8",
        "SLOT_CONF_MARGIN": "1", "CONF_NO_CUMMAX": "1", "PF_PAIR_MARGIN": "0.35", "CONF_X_OFF": "0",
        "SLOT_POS": "0.2", "SLOT_NEG": "0.3",
    }
    arm_dir = f"{OUT}/v21c"
    gate_dir = f"{OUT}/gate_v21c"
    os.makedirs(arm_dir, exist_ok=True)
    os.makedirs(gate_dir, exist_ok=True)
    log("Training v21c (100 steps, FULL-WRITE EP_CONSOL_TOPK=0 + SLOT_WRITE_TOPK=2 + SLOT_LS_LAM=0.15 + v2.1 abstain & LONG_EP_MAX=72)...")
    with open(f"{arm_dir}/train.log", "w", buffering=1) as fh:
        p = subprocess.run([sys.executable, f"{BASE}/run_v21_arm.py", "v21c", "100", ck_v2b, arm_dir],
                           cwd=LTM, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"v21c train rc={p.returncode}")
    blanks = sorted(glob.glob(f"{arm_dir}/*_blank.pt")) or sorted(glob.glob(f"{arm_dir}/*_last.pt"))
    best_ck = blanks[0]
    log(f"Running Gate Eval on v21c ({best_ck})...")
    with open(f"{gate_dir}/gate_v21c.log", "w", buffering=1) as fh:
        p = subprocess.run([sys.executable, "ops/evals/v2_post_gate_eval.py", best_ck, "v21b", gate_dir, "v21c_best"],
                           cwd=LTM, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"v21c gate rc={p.returncode}")
    shutil.copy2(best_ck, f"{OUT}/v21c_best.pt")
    subprocess.run(f"tar czf {OUT}/v21c_metrics.tgz -C {OUT} gate_v21c v21c/train_log.json v21c/train.log", shell=True, check=True)
    open(f"{BASE}/V21C_DONE", "w").write("ok")
    log("V21C_DONE!")
except Exception as e:
    import traceback
    tb = traceback.format_exc()
    log(f"V21C_FAILED: {e}\n{tb}")
    open(f"{BASE}/V21C_FAILED", "w").write(tb)
    sys.exit(1)
