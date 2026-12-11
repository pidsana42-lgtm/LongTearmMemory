#!/usr/bin/env python3
"""Remote pipeline executed inside Colab L4 VM (/content/colab_pipeline.py)."""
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
LOG_F = open("/content/pipeline.log", "a", buffering=1)


def log(msg: str) -> None:
    line = f"[{(time.time() - T0) / 60:6.1f}m] {msg}"
    print(line, flush=True)
    LOG_F.write(line + "\n")


def run_cmd(cmd, cwd=LTM, env_extra=None, log_path=None):
    env = {**os.environ, **(env_extra or {})}
    if log_path:
        with open(log_path, "w") as fh:
            p = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    else:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=LOG_F, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = ""
        if log_path and os.path.exists(log_path):
            tail = "\n".join(open(log_path).read().splitlines()[-30:])
        log(f"ERROR rc={p.returncode} cmd={cmd}\n{tail}")
        raise RuntimeError(f"Command failed rc={p.returncode}: {cmd}")


try:
    # Stage 0a: GPU guard -> v2c (8192x256d slots) only fits L4/A100-class (SM>=8); T4 16GB OOMs on every episode
    import torch
    gpu_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_ok else "CPU"
    cap_major = torch.cuda.get_device_capability(0)[0] if gpu_ok else 0
    log(f"CUDA GPU: {gpu_name} (SM={cap_major}, bf16_hw={cap_major >= 8})")
    if cap_major < 8:
        open("/content/WRONG_GPU", "w").write(f"{gpu_name} SM={cap_major}")
        raise RuntimeError(
            f"WRONG_GPU: {gpu_name} (SM={cap_major}) is not L4/A100-class; v2c flat 8192x256d slots OOMs on 16GB T4. "
            "Recreate the session with: colab new -s v2l4 --gpu L4 (verify the GPU line before relaunching)."
        )

    # Stage 0: Setup & HF checkpoint download
    log("Stage 0: unpacking /content/ltm_code.tgz + /content/ltm_colab_v2c.tgz & installing packages...")
    if os.path.exists("/content/ltm_code.tgz"):
        subprocess.run(f"tar xzf /content/ltm_code.tgz -C {LTM}", shell=True, check=True)
    subprocess.run(f"tar xzf /content/ltm_colab_v2c.tgz -C {LTM}", shell=True, check=True)
    subprocess.run(
        "pip install -q 'transformers>=5' accelerate huggingface_hub",
        shell=True, check=False, stdout=LOG_F, stderr=subprocess.STDOUT,
    )
    if cap_major >= 8:
        subprocess.run("pip install -q flash-linear-attention", shell=True, check=False, stdout=LOG_F, stderr=subprocess.STDOUT)

    from huggingface_hub import hf_hub_download
    os.makedirs("/content/hf_ckpts", exist_ok=True)
    ck_v30g = hf_hub_download("Jommarn/ltm-ckpts-public", "v30g/v30g_s100.pt", local_dir="/content/hf_ckpts")
    skip_d6 = os.environ.get("SKIP_D6", "1") == "1"
    ck_v31b = None if skip_d6 else hf_hub_download("Jommarn/ltm-ckpts-public", "v31b/v31b_s100.pt", local_dir="/content/hf_ckpts")
    open("/content/STAGE0_DONE", "w").write("ok")
    log(f"Stage 0 complete (SKIP_D6={skip_d6}).")

    # Stage 1: D-6 (skipped if already done)
    if not skip_d6:
        log("Stage 1: running D-6 (general_check v30g & v31b + LongMemEval 500 oracle items on v31b)...")
        d6_dir = f"{OUT}/d6"
        os.makedirs(d6_dir, exist_ok=True)
        run_cmd([sys.executable, "ops/evals/run_d6_v31b.py", ck_v31b, ck_v30g, d6_dir], log_path=f"{d6_dir}/d6.log")
        subprocess.run(f"tar czf {OUT}/d6_results.tgz -C {OUT} d6", shell=True, check=True)
        shutil.rmtree(os.path.dirname(ck_v31b), ignore_errors=True)
        open("/content/STAGE1_D6_DONE", "w").write("ok")
        log("Stage 1 (D-6) complete -> /content/out/d6_results.tgz ready.")

    # Stage 2: Calibrate v2c (Routerless Flat 1 x 8192 x 256d slots at L18 + 2048 at L12, no L22)
    log("Stage 2: calibrating v2c init on multifact_train_v8_nearmiss.jsonl...")
    init_v2c = "/content/init_v2c.pt"
    run_cmd(
        [sys.executable, "ops/evals/calibrate_v2_init.py", ck_v30g, "v2c", init_v2c],
        env_extra={"V2_CAL_DATA": "dataset/multifact_train_v8_nearmiss.jsonl"},
        log_path=f"{OUT}/cal_v2c.log",
    )
    shutil.copy2(init_v2c + ".cal.json", f"{OUT}/cal_v2c.json")
    shutil.rmtree("/content/hf_ckpts", ignore_errors=True)
    open("/content/STAGE2_CAL_DONE", "w").write("ok")
    log("Stage 2 (Calibrate v2c) complete.")

    # Stage 3: Train v2c (160 steps, native bfloat16 on L4, saves mid-checkpoint at step 80 and final at 160)
    steps = int(os.environ.get("V2C_STEPS", "160"))
    log(f"Stage 3: training v2c (flat 1x8192x256d slots, bfloat16, {steps} steps)...")
    v2c_dir = f"{OUT}/v2c"
    os.makedirs(v2c_dir, exist_ok=True)
    run_cmd([sys.executable, "run_train_v2c.py", init_v2c, v2c_dir, str(steps)], log_path=f"{v2c_dir}/train.log")
    if os.path.exists(init_v2c):
        os.remove(init_v2c)
    open("/content/STAGE3_TRAIN_DONE", "w").write("ok")
    log("Stage 3 (Train v2c) complete.")

    # Stage 4: Post-Training V2_PLAN_TH.md Gate Evaluation
    blanks = sorted(glob.glob(f"{v2c_dir}/*_blank.pt"))
    lasts = sorted(glob.glob(f"{v2c_dir}/*_last.pt"))
    if not (blanks or lasts):
        tl = f"{v2c_dir}/train.log"
        lines = open(tl).read().splitlines() if os.path.exists(tl) else []
        oom = sum(1 for l in lines if "OOM" in l)
        raise RuntimeError(
            f"NO_CHECKPOINT: Stage 3 exited but saved no checkpoint ({oom} OOM lines in train.log). "
            "Tail (last 20 lines):\n" + "\n".join(lines[-20:])
        )
    best_ck = (blanks or lasts)[0]
    log(f"Stage 4: running V2_PLAN_TH.md Gate Evaluation on {best_ck}...")
    gate_dir = f"{OUT}/gate"
    os.makedirs(gate_dir, exist_ok=True)
    run_cmd(
        [sys.executable, "ops/evals/v2_post_gate_eval.py", best_ck, "v2c", gate_dir, "v2c_flat8k_best"],
        log_path=f"{gate_dir}/gate_v2c.log",
    )
    subprocess.run(
        f"tar czf {OUT}/v2c_metrics.tgz -C {OUT} cal_v2c.json cal_v2c.log gate v2c/train_log.json v2c/train.log",
        shell=True, check=True,
    )
    shutil.copy2(best_ck, f"{OUT}/v2c_best.pt")
    open("/content/ALL_DONE", "w").write("ok")
    log("ALL_DONE! Metrics -> /content/out/v2c_metrics.tgz, Checkpoint -> /content/out/v2c_best.pt")
except Exception as e:
    import traceback
    tb = traceback.format_exc()
    log(f"PIPELINE FAILED: {e}\n{tb}")
    open("/content/PIPELINE_FAILED", "w").write(tb)
    sys.exit(1)
