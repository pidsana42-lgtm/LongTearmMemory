#!/usr/bin/env python3
"""Modal L4 runner for Arm C (v2c: Routerless Flat 1x8192x256d Slots at L18 + 2048 at L12, no L22)."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
import modal

APP_NAME = "ltm-v2c-l4"
VOL_NAME = "ltm-v2c-vol"
REMOTE_CODE = "/root/ltm"
WORK_DIR = Path(__file__).resolve().parent / "work"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.0.0",
        "accelerate",
        "huggingface_hub",
        "tokenizers",
        "safetensors",
        "flash-linear-attention",
    )
)


@app.function(
    image=image,
    gpu="L4",
    timeout=5 * 3600,
    volumes={"/vol": vol},
    env={"HF_HOME": "/vol/hf_cache"},
)
def run_v2c_pipeline(steps: int = 160) -> dict:
    import torch
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    out_root = "/vol/v2c_out"
    if os.path.exists(out_root):
        shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root, exist_ok=True)
    log_f = open(f"{out_root}/pipeline.log", "w", buffering=1)

    def log(msg: str) -> None:
        line = f"[{(time.time() - t0) / 60:6.1f}m] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    stop_commit = threading.Event()

    def committer():
        while not stop_commit.wait(90.0):
            try:
                vol.commit()
            except Exception:
                pass

    ct = threading.Thread(target=committer, daemon=True)
    ct.start()

    def run_cmd(cmd, env_extra=None, log_path=None):
        env = {**os.environ, **(env_extra or {})}
        if log_path:
            with open(log_path, "w", buffering=1) as fh:
                p = subprocess.run(cmd, cwd=REMOTE_CODE, env=env, stdout=fh, stderr=subprocess.STDOUT)
        else:
            p = subprocess.run(cmd, cwd=REMOTE_CODE, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        vol.commit()
        if p.returncode != 0:
            tail = "\n".join(open(log_path).read().splitlines()[-35:]) if (log_path and os.path.exists(log_path)) else ""
            log(f"ERROR rc={p.returncode} cmd={cmd}\n{tail}")
            raise RuntimeError(f"Command failed rc={p.returncode}: {cmd}")

    try:
        os.makedirs(REMOTE_CODE, exist_ok=True)
        subprocess.run(f"tar xzf /vol/ltm_colab_v2c.tgz -C {REMOTE_CODE}", shell=True, check=True)
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        log(f"Modal GPU: {gpu_name} (SM={cap[0]}.{cap[1]}, VRAM={vram_gb:.2f} GB)")

        log("Stage 0: downloading base checkpoint v30g/v30g_s100.pt from Jommarn/ltm-ckpts-public...")
        os.makedirs("/tmp/hf_ckpts", exist_ok=True)
        ck_v30g = hf_hub_download("Jommarn/ltm-ckpts-public", "v30g/v30g_s100.pt", local_dir="/tmp/hf_ckpts")
        open(f"{out_root}/STAGE0_DONE", "w").write("ok")
        vol.commit()

        log("Stage 2: calibrating v2c init on multifact_train_v8_nearmiss.jsonl...")
        init_v2c = "/tmp/init_v2c.pt"
        run_cmd(
            [sys.executable, "ops/evals/calibrate_v2_init.py", ck_v30g, "v2c", init_v2c],
            env_extra={"V2_CAL_DATA": "dataset/multifact_train_v8_nearmiss.jsonl"},
            log_path=f"{out_root}/cal_v2c.log",
        )
        shutil.copy2(init_v2c + ".cal.json", f"{out_root}/cal_v2c.json")
        shutil.rmtree("/tmp/hf_ckpts", ignore_errors=True)
        open(f"{out_root}/STAGE2_CAL_DONE", "w").write("ok")
        vol.commit()
        log("Stage 2 complete.")

        log(f"Stage 3: training v2c (flat 1x8192x256d slots, bfloat16, {steps} steps, accum=16, LONG_EP_MAX=32)...")
        v2c_dir = f"{out_root}/v2c"
        os.makedirs(v2c_dir, exist_ok=True)
        run_cmd([sys.executable, "run_train_v2c.py", init_v2c, v2c_dir, str(steps)], log_path=f"{v2c_dir}/train.log")
        if os.path.exists(init_v2c):
            os.remove(init_v2c)
        open(f"{out_root}/STAGE3_TRAIN_DONE", "w").write("ok")
        vol.commit()
        log("Stage 3 complete.")

        blanks = sorted(glob.glob(f"{v2c_dir}/*_blank.pt"))
        lasts = sorted(glob.glob(f"{v2c_dir}/*_last.pt"))
        if not (blanks or lasts):
            raise RuntimeError("NO_CHECKPOINT saved in Stage 3")
        best_ck = (blanks or lasts)[0]

        log(f"Stage 4: running V2_PLAN_TH.md Gate Evaluation on {best_ck}...")
        gate_dir = f"{out_root}/gate"
        os.makedirs(gate_dir, exist_ok=True)
        run_cmd(
            [sys.executable, "ops/evals/v2_post_gate_eval.py", best_ck, "v2c", gate_dir, "v2c_flat8k_best"],
            log_path=f"{gate_dir}/gate_v2c.log",
        )
        shutil.copy2(best_ck, f"{out_root}/v2c_best.pt")
        subprocess.run(
            f"tar czf {out_root}/v2c_metrics.tgz -C {out_root} cal_v2c.json cal_v2c.log gate v2c/train_log.json v2c/train.log",
            shell=True, check=True,
        )
        open(f"{out_root}/ALL_DONE", "w").write("ok")
        vol.commit()
        log("ALL_DONE! Metrics & checkpoint committed to /vol/v2c_out/")
        return {"status": "ok", "best_ck": best_ck}
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        log(f"PIPELINE FAILED: {e}\n{tb}")
        open(f"{out_root}/PIPELINE_FAILED", "w").write(tb)
        vol.commit()
        raise
    finally:
        stop_commit.set()
        vol.commit()


@app.local_entrypoint()
def main(steps: int = 160):
    res = run_v2c_pipeline.remote(steps=steps)
    print("MODAL_DONE:", res, flush=True)
