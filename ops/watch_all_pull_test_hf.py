#!/usr/bin/env python3
"""Unified Mac Daemon: watches BOTH Modal L4 ('ltm-v2c-vol:/v2c_out') AND Kaggle ('pornsirithabunsri/ltm-v2-slots').
Automatically:
  1. Pulls cal_v2c.json from Modal -> saves locally
  2. Pulls mid-run v2c checkpoint (step 80) from Modal -> runs local Mac MPS test -> pushes to HF v2c/v2c_s80_mid.pt
  3. Pulls final v2c checkpoint + gate evals from Modal -> runs local Mac MPS test -> pushes to HF v2c/v2c_s160_flat8k_best.pt
  4. Watches Kaggle ltm-v2-slots -> when COMPLETE, pulls v2a & v2b + gate evals -> runs local Mac MPS tests sequentially
     (1 job at a time for 16GB Mac safety!) -> pushes v2a/ & v2b/ + gate evals to HF!
"""
import glob
import json
import os
import subprocess
import sys
import time

ROOT = "/Users/phonsirithabunsri/LongTearmMemory"
MODAL = "/opt/anaconda3/bin/modal"
KAGGLE = "/opt/anaconda3/bin/kaggle"
HELPER = f"{ROOT}/ops/local_test_and_push_hf.py"
VOL = "ltm-v2c-vol"
COLAB_OUT = f"{ROOT}/ops/colab_out_v2c"
KAGGLE_OUT = f"{ROOT}/ops/kaggle_out_v2_slots"
os.makedirs(COLAB_OUT, exist_ok=True)
os.makedirs(KAGGLE_OUT, exist_ok=True)

LOG_P = f"{COLAB_OUT}/unified_watcher.log"
LF = open(LOG_P, "a", buffering=1)
T0 = time.time()


def wlog(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time()-T0)/60:5.1f}m] {msg}"
    print(line, flush=True)
    LF.write(line + "\n")


def modal_ls(remote_dir: str) -> list[str]:
    p = subprocess.run([MODAL, "volume", "ls", "--json", VOL, remote_dir],
                       capture_output=True, text=True, timeout=45)
    if p.returncode != 0 or not p.stdout.strip():
        wlog(f"[modal] ls {remote_dir} failed rc={p.returncode}: {(p.stderr or '').strip()[:200]}")
        return []
    try:
        items = json.loads(p.stdout)
        out = []
        for x in items:
            name = x.get("filename") or x.get("Filename") or x.get("path") or ""
            if name:
                out.append(os.path.basename(name.rstrip("/")))
        return out
    except Exception as e:
        wlog(f"[modal] ls {remote_dir} parse error: {e}")
        return []


def modal_read_text(remote_path: str) -> str:
    p = subprocess.run([MODAL, "volume", "get", VOL, remote_path, "-"],
                       capture_output=True, text=True, timeout=60)
    return p.stdout if p.returncode == 0 else ""


def modal_pull(remote_path: str, local_path: str) -> bool:
    wlog(f"[modal] pulling {remote_path} -> {local_path}")
    if os.path.exists(local_path) and os.path.isfile(local_path):
        os.remove(local_path)
    p = subprocess.run([MODAL, "volume", "get", "--force", VOL, remote_path, local_path],
                       capture_output=True, text=True, timeout=900)
    ok = (p.returncode == 0 and os.path.exists(local_path) and os.path.getsize(local_path) > 0)
    wlog(f"[modal] pull {'OK' if ok else 'FAIL'} ({os.path.getsize(local_path)//1024 if ok else 0} KB)")
    return ok


def kaggle_status() -> str:
    p = subprocess.run([KAGGLE, "kernels", "status", "pornsirithabunsri/ltm-v2-slots"],
                       capture_output=True, text=True, timeout=30)
    return p.stdout.strip()


def hf_push_file(local_path: str, path_in_repo: str) -> None:
    if os.path.exists(local_path):
        wlog(f"[hf] pushing {local_path} -> {path_in_repo}")
        subprocess.run([sys.executable, HELPER, "file", local_path, path_in_repo])
    else:
        wlog(f"[hf] skip missing {local_path}")


done_flags = set()
modal_active = True
kaggle_active = True

wlog("Unified Watcher started (Modal L4 v2c [ltm-v2c-vol] + Kaggle ltm-v2-slots + Local Mac MPS Test + Auto HF Push)")

while modal_active or kaggle_active:
    # --- 1. Check Modal v2c ---
    if modal_active:
        try:
            top_files = set(modal_ls("v2c_out"))
            flags = sorted(f for f in ("STAGE0_DONE", "STAGE2_CAL_DONE", "STAGE3_TRAIN_DONE", "ALL_DONE", "PIPELINE_FAILED") if f in top_files)
            p_lines = modal_read_text("v2c_out/pipeline.log").splitlines() if "pipeline.log" in top_files else []
            v2c_files = modal_ls("v2c_out/v2c") if "v2c" in top_files else []
            t_lines = [
                l for l in (modal_read_text("v2c_out/v2c/train.log").splitlines() if "train.log" in v2c_files else [])
                if l.startswith('{"step"') or l.startswith("CHECK") or "OOM" in l
            ]
            cks = sorted(f for f in v2c_files if f.endswith("_blank.pt")) or sorted(f for f in v2c_files if f.endswith("_last.pt"))
            wlog(f"[modal] flags={flags} | pipe={p_lines[-1] if p_lines else 'building/starting...'} | "
                 f"train={t_lines[-1][:120] if t_lines else '-'}")

            if "STAGE2_CAL_DONE" in flags and "cal_v2c" not in done_flags:
                if modal_pull("v2c_out/cal_v2c.json", f"{COLAB_OUT}/cal_v2c.json"):
                    done_flags.add("cal_v2c")

            if cks and "STAGE3_TRAIN_DONE" not in flags and "mid_v2c" not in done_flags:
                mid_ck = f"{COLAB_OUT}/v2c_s80_mid.pt"
                modal_pull("v2c_out/v2c/train_log.json", f"{COLAB_OUT}/v2c_train_log_mid.json")
                if modal_pull(f"v2c_out/v2c/{cks[0]}", mid_ck):
                    wlog("[modal] running local Mac MPS test + HF upload on mid-run v2c_s80_mid.pt...")
                    subprocess.run([sys.executable, HELPER, "ckpt", mid_ck, "v2c", "v2c/v2c_s80_mid.pt"])
                    done_flags.add("mid_v2c")

            if "PIPELINE_FAILED" in flags:
                modal_pull("v2c_out/pipeline.log", f"{COLAB_OUT}/modal_pipeline_failed.log")
                modal_pull("v2c_out/PIPELINE_FAILED", f"{COLAB_OUT}/MODAL_PIPELINE_FAILED.txt")
                if "train.log" in v2c_files:
                    modal_pull("v2c_out/v2c/train.log", f"{COLAB_OUT}/v2c_train_failed.log")
                wlog("[modal] PIPELINE_FAILED pulled for inspection.")
                modal_active = False

            elif "ALL_DONE" in flags:
                mtgz = f"{COLAB_OUT}/v2c_metrics.tgz"
                if modal_pull("v2c_out/v2c_metrics.tgz", mtgz):
                    subprocess.run(f"tar xzf {mtgz} -C {COLAB_OUT}", shell=True)
                best_p = f"{COLAB_OUT}/v2c_s160_flat8k_best.pt"
                modal_pull("v2c_out/v2c_best.pt", best_p)
                modal_pull("v2c_out/pipeline.log", f"{COLAB_OUT}/pipeline.log")
                modal_pull("v2c_out/pipeline_resume.log", f"{COLAB_OUT}/pipeline_resume.log")
                modal_pull("v2c_out/cal_v2c.log", f"{COLAB_OUT}/cal_v2c.log")
                modal_active = False
                hf_push_file(mtgz, "v2c/v2c_metrics.tgz")
                hf_push_file(f"{COLAB_OUT}/pipeline.log", "v2c/pipeline.log")
                hf_push_file(f"{COLAB_OUT}/pipeline_resume.log", "v2c/pipeline_resume.log")
                hf_push_file(f"{COLAB_OUT}/cal_v2c.json", "v2c/cal_v2c.json")
                hf_push_file(f"{COLAB_OUT}/cal_v2c.log", "v2c/cal_v2c.log")
                hf_push_file(f"{COLAB_OUT}/v2c_train_log_mid.json", "v2c/train_log_stage_a_mid.json")
                hf_push_file(f"{COLAB_OUT}/v2c/train_log.json", "v2c/train_log_resume.json")
                hf_push_file(f"{COLAB_OUT}/v2c/train_log_stage_a.json", "v2c/train_log_stage_a.json")
                hf_push_file(f"{COLAB_OUT}/v2c/train.log", "v2c/train.log")
                if os.path.exists(best_p):
                    wlog("[modal] ALL_DONE! Running local Mac MPS test + HF push on final v2c_s160_flat8k_best.pt...")
                    subprocess.run([sys.executable, HELPER, "ckpt", best_p, "v2c",
                                    "v2c/v2c_s160_flat8k_best.pt", f"{COLAB_OUT}/gate"])
        except Exception as e:
            wlog(f"[modal] poll exception: {e}")

    # --- 2. Check Kaggle ---
    if kaggle_active:
        try:
            kst = kaggle_status()
            wlog(f"[kaggle] {kst}")
            if "COMPLETE" in kst:
                dl_dir = f"{KAGGLE_OUT}/v2_final"
                os.makedirs(dl_dir, exist_ok=True)
                wlog(f"[kaggle] COMPLETE! Downloading outputs -> {dl_dir} ...")
                subprocess.run([KAGGLE, "kernels", "output", "pornsirithabunsri/ltm-v2-slots", "-p", dl_dir],
                               timeout=5400)
                for arm_k in ("v2a", "v2b"):
                    cks = sorted(glob.glob(f"{dl_dir}/{arm_k}/*_blank.pt")) or sorted(glob.glob(f"{dl_dir}/{arm_k}/*_last.pt"))
                    if cks:
                        hf_name = f"{arm_k}/{arm_k}_s160_best.pt"
                        wlog(f"[kaggle] running local Mac MPS test + HF push for {arm_k} ({cks[0]})...")
                        subprocess.run([sys.executable, HELPER, "ckpt", cks[0], arm_k, hf_name, f"{dl_dir}/gate_evals"])
                    hf_push_file(f"{dl_dir}/cal_{arm_k}.json", f"{arm_k}/cal_{arm_k}.json")
                    hf_push_file(f"{dl_dir}/{arm_k}/run.log", f"{arm_k}/run.log")
                if os.path.isdir(f"{dl_dir}/s0_evals"):
                    wlog("[kaggle] uploading s0_evals folder to HF...")
                    subprocess.run([sys.executable, HELPER, "folder", f"{dl_dir}/s0_evals", "v2_common/s0_evals"])
                kaggle_active = False
            elif "ERROR" in kst or "CANCEL" in kst:
                err_dir = f"{KAGGLE_OUT}/v2_err_log"
                os.makedirs(err_dir, exist_ok=True)
                subprocess.run([KAGGLE, "kernels", "output", "pornsirithabunsri/ltm-v2-slots", "-p", err_dir], timeout=600)
                wlog(f"[kaggle] stopped with status {kst}; logs saved to {err_dir}")
                kaggle_active = False
        except Exception as e:
            wlog(f"[kaggle] poll exception: {e}")

    if modal_active or kaggle_active:
        time.sleep(150)

wlog("ALL CLOUD JOBS (MODAL v2c + KAGGLE v2a/v2b) PULLED, TESTED LOCALLY ON MAC, AND PUSHED TO HF!")
