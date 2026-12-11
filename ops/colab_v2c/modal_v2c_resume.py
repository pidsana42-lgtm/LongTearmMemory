#!/usr/bin/env python3
"""Modal L4 resume runner for Arm C (v2c).

Continues training from the step-80 blank checkpoint saved by the first run
(which is capped at 5h), for the remaining 80 steps, then runs the gate eval.

Differences vs modal_v2c_l4.py:
  - does NOT wipe /vol/v2c_out (keeps the step-80 checkpoint + cal artifacts)
  - initializes from the existing *_blank.pt / *_last.pt in /vol/v2c_out/v2c
  - timeout=12h so the 80-step continuation + gate eval completes comfortably
  - env deps pinned to the exact versions the first run used
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import threading
import time

import modal

APP_NAME = "ltm-v2c-resume"
VOL_NAME = "ltm-v2c-vol"
REMOTE_CODE = "/root/ltm"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.26.0",
        "tokenizers==0.23.3",
        "accelerate==1.16.0",
        "safetensors==0.8.0",
        "huggingface_hub==2.6.0",
        "flash-linear-attention==0.6.1",
    )
)


@app.function(
    image=image,
    gpu="L4",
    timeout=12 * 3600,
    volumes={"/vol": vol},
    env={"HF_HOME": "/vol/hf_cache"},
)
def run_v2c_resume(steps: int = 80) -> dict:
    t0 = time.time()
    out_root = "/vol/v2c_out"
    v2c_dir = f"{out_root}/v2c"
    os.makedirs(v2c_dir, exist_ok=True)
    log_f = open(f"{out_root}/pipeline_resume.log", "w", buffering=1)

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

    threading.Thread(target=committer, daemon=True).start()

    def run_cmd(cmd, log_path=None):
        env = {**os.environ}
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

        import torch
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        log(f"Modal GPU: {gpu_name} (SM={cap[0]}.{cap[1]}, VRAM={vram_gb:.2f} GB) [RESUME MODE: out_root NOT wiped]")

        ck_candidates = sorted(glob.glob(f"{v2c_dir}/*_blank.pt")) or sorted(glob.glob(f"{v2c_dir}/*_last.pt"))
        init_ckpt = ck_candidates[0] if ck_candidates else None
        if not init_ckpt or not os.path.exists(init_ckpt) or os.path.getsize(init_ckpt) < 100 * 2**20:
            raise RuntimeError(f"RESUME_INIT_MISSING: no usable step-80 checkpoint under {v2c_dir}")
        log(f"Resuming from {init_ckpt} ({os.path.getsize(init_ckpt)/2**20:.1f} MiB), steps={steps}")

        old_log = f"{v2c_dir}/train_log.json"
        if os.path.exists(old_log) and not os.path.exists(f"{v2c_dir}/train_log_stage_a.json"):
            shutil.copy2(old_log, f"{v2c_dir}/train_log_stage_a.json")

        log(f"Stage 3R: training v2c continuation ({steps} steps, accum=16, LONG_EP_MAX=32)...")
        run_cmd([sys.executable, "run_train_v2c.py", init_ckpt, v2c_dir, str(steps)], log_path=f"{v2c_dir}/train.log")
        open(f"{out_root}/STAGE3_TRAIN_DONE", "w").write("ok")
        vol.commit()
        log("Stage 3R complete.")

        blanks = sorted(glob.glob(f"{v2c_dir}/*_blank.pt"))
        lasts = sorted(glob.glob(f"{v2c_dir}/*_last.pt"))
        if not (blanks or lasts):
            raise RuntimeError("NO_CHECKPOINT saved in Stage 3R")
        best_ck = (blanks or lasts)[0]

        log(f"Stage 4R: running V2_PLAN_TH.md Gate Evaluation on {best_ck}...")
        gate_dir = f"{out_root}/gate"
        os.makedirs(gate_dir, exist_ok=True)
        run_cmd(
            [sys.executable, "ops/evals/v2_post_gate_eval.py", best_ck, "v2c", gate_dir, "v2c_flat8k_best"],
            log_path=f"{gate_dir}/gate_v2c.log",
        )
        shutil.copy2(best_ck, f"{out_root}/v2c_best.pt")
        entries = [
            e for e in (
                "cal_v2c.json", "cal_v2c.log", "gate",
                "v2c/train_log.json", "v2c/train_log_stage_a.json", "v2c/train.log",
            ) if os.path.exists(f"{out_root}/{e}")
        ]
        subprocess.run(
            f"tar czf {out_root}/v2c_metrics.tgz -C {out_root} " + " ".join(entries),
            shell=True, check=True,
        )
        open(f"{out_root}/ALL_DONE", "w").write("ok")
        vol.commit()
        log("ALL_DONE! Metrics & checkpoint committed to /vol/v2c_out/")
        return {"status": "ok", "best_ck": best_ck, "resumed": True}
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        log(f"RESUME FAILED: {e}\n{tb}")
        open(f"{out_root}/RESUME_FAILED", "w").write(tb)
        vol.commit()
        raise
    finally:
        stop_commit.set()
        vol.commit()


@app.local_entrypoint()
def main(steps: int = 80):
    res = run_v2c_resume.remote(steps=steps)
    print("MODAL_RESUME_DONE:", res, flush=True)
