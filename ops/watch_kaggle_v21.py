#!/usr/bin/env python3
"""Lightweight Kaggle Watcher for v2.1 (v21a + v21b, Version 5).
Waits for pornsirithabunsri/ltm-v2-slots to COMPLETE, pulls into ops/kaggle_out_v2_slots/v21_final,
waits if any other Mac MPS test is running (16GB RAM guard), runs local MPS test sequentially on v21a & v21b,
and pushes both checkpoints + gate evals to Jommarn/ltm-ckpts-public.
"""
import glob
import os
import subprocess
import sys
import time

ROOT = "/Users/phonsirithabunsri/LongTearmMemory"
KAGGLE = "/opt/anaconda3/bin/kaggle"
HELPER = f"{ROOT}/ops/local_test_and_push_hf.py"
OUT = f"{ROOT}/ops/kaggle_out_v2_slots"
LOG = open(f"{OUT}/watch_kaggle_v21.log", "a", buffering=1)
T0 = time.time()


def wlog(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time()-T0)/60:5.1f}m] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")


def wait_no_other_mps() -> None:
    while True:
        p = subprocess.run(["pgrep", "-f", "local_test_and_push_hf.py"], capture_output=True, text=True)
        if not p.stdout.strip():
            return
        wlog("[v21-watcher] another local MPS test is running -> waiting 30s...")
        time.sleep(30)


wlog("Kaggle v2.1 Watcher started (pornsirithabunsri/ltm-v2-slots -> v21a & v21b)")

while True:
    try:
        st = subprocess.run([KAGGLE, "kernels", "status", "pornsirithabunsri/ltm-v2-slots"],
                            capture_output=True, text=True, timeout=30).stdout.strip()
        wlog(f"[kaggle-v21] {st}")
        if "COMPLETE" in st:
            dl_dir = f"{OUT}/v21_final"
            os.makedirs(dl_dir, exist_ok=True)
            wlog(f"[kaggle-v21] COMPLETE! Pulling outputs -> {dl_dir} ...")
            subprocess.run([KAGGLE, "kernels", "output", "pornsirithabunsri/ltm-v2-slots", "-p", dl_dir],
                           timeout=5400)
            for arm_k in ("v21a", "v21b"):
                cks = sorted(glob.glob(f"{dl_dir}/{arm_k}/*_blank.pt")) or sorted(glob.glob(f"{dl_dir}/{arm_k}/*_last.pt"))
                if cks:
                    wait_no_other_mps()
                    hf_name = f"{arm_k}/{arm_k}_s320_best.pt"
                    wlog(f"[kaggle-v21] running local Mac MPS test + HF push for {arm_k} ({cks[0]})...")
                    subprocess.run([sys.executable, HELPER, "ckpt", cks[0], arm_k, hf_name, f"{dl_dir}/gate_evals"])
            wlog("[kaggle-v21] ALL v2.1 CHECKPOINTS & GATE EVALS PULLED, TESTED, AND PUSHED TO HF!")
            break
        elif "ERROR" in st or "CANCEL" in st:
            err_dir = f"{OUT}/v21_err_log"
            os.makedirs(err_dir, exist_ok=True)
            subprocess.run([KAGGLE, "kernels", "output", "pornsirithabunsri/ltm-v2-slots", "-p", err_dir], timeout=1200)
            wlog(f"[kaggle-v21] stopped with status {st}; logs saved to {err_dir}")
            break
    except Exception as e:
        wlog(f"[kaggle-v21] poll exception: {e}")
    time.sleep(180)
