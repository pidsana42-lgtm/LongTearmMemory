#!/usr/bin/env python3
"""Supervisor for the v2c step-80 resume handoff.

Flow:
  1. Poll ltm-v2c-vol:/v2c_out/v2c until the step-80 checkpoint appears (blank preferred).
  2. Wait until the unified watcher has pulled the checkpoint locally (stable size)
     or pushed v2c/v2c_s80_mid.pt to HF. Self-pull a backup copy if that stalls.
  3. Stop app A (the 5h-limited run) and confirm it is really stopped.
  4. Launch modal_v2c_resume.py detached (12h timeout, continues 80 more steps).
"""
import json
import os
import subprocess
import sys
import time

ROOT = "/Users/phonsirithabunsri/LongTearmMemory"
MODAL = "/opt/anaconda3/bin/modal"
VOL = "ltm-v2c-vol"
APP_A = "ap-G4YgI0DYGNJKK3o8f9tRIz"
RESUME_SCRIPT = f"{ROOT}/ops/colab_v2c/modal_v2c_resume.py"
COLAB_OUT = f"{ROOT}/ops/colab_out_v2c"
LOCAL_MID = f"{COLAB_OUT}/v2c_s80_mid.pt"
LOG = f"{COLAB_OUT}/v2c_resume_supervisor.log"
HF_REPO = "Jommarn/ltm-ckpts-public"
HF_MID = "v2c/v2c_s80_mid.pt"
CKPT_MIN_BYTES = 500 * 2**20


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sh(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"


def app_list():
    rc, out, _ = sh([MODAL, "app", "list", "--json"], timeout=60)
    if rc != 0 or not out.strip():
        return []
    try:
        return json.loads(out)
    except Exception:
        return []


def vol_ls(remote_dir):
    rc, out, err = sh([MODAL, "volume", "ls", "--json", VOL, remote_dir], timeout=60)
    if rc != 0 or not out.strip():
        return []
    try:
        return json.loads(out)
    except Exception:
        return []


def human_to_bytes(s):
    s = str(s or "").strip()
    units = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4}
    parts = s.split()
    if len(parts) == 2 and parts[1] in units:
        try:
            return int(float(parts[0]) * units[parts[1]])
        except Exception:
            return 0
    try:
        return int(s)
    except Exception:
        return 0


def file_map(entries):
    out = {}
    for e in entries:
        name = os.path.basename(str(e.get("filename", "")).rstrip("/"))
        if name:
            out[name] = human_to_bytes(e.get("size", 0))
    return out


def app_a_state():
    rc, out, _ = sh([MODAL, "app", "list", "--json"], timeout=60)
    if rc != 0 or not out.strip():
        return "unknown"
    try:
        data = json.loads(out)
    except Exception:
        return "unknown"
    for x in data:
        if x.get("app_id") == APP_A:
            return str(x.get("state", "unknown"))
    return "gone"


def hf_mid_exists():
    try:
        from huggingface_hub import HfApi
        return HfApi().file_exists(HF_REPO, HF_MID, repo_type="model")
    except Exception as e:
        log(f"HF check error: {e}")
        return False


def main():
    os.makedirs(COLAB_OUT, exist_ok=True)

    log("Supervisor started: waiting for step-80 checkpoint on volume (deadline 4h)...")
    log(f"app A state: {app_a_state()}")

    deadline = time.time() + 4 * 3600
    ckname = None
    cksz = 0
    while time.time() < deadline:
        flags = set(file_map(vol_ls("v2c_out")).keys())
        if "ALL_DONE" in flags:
            log("ALL_DONE already present (unexpected) -> nothing to do; supervisor exits.")
            return
        if "RESUME_FAILED" in flags:
            log("RESUME_FAILED present -> supervisor exits.")
            return

        v2c_files = file_map(vol_ls("v2c_out/v2c"))
        blanks = sorted(n for n in v2c_files if n.endswith("_blank.pt"))
        lasts = sorted(n for n in v2c_files if n.endswith("_last.pt"))
        pick = blanks[0] if blanks else (lasts[0] if lasts else None)
        sz = v2c_files.get(pick, 0) if pick else 0

        log(f"poll: v2c files={sorted(v2c_files)} | pick={pick} size={sz/2**20:.0f}MiB | appA={app_a_state()}")
        if pick and sz >= CKPT_MIN_BYTES:
            ckname, cksz = pick, sz
            log(f"Checkpoint detected: {ckname} ({sz/2**20:.0f} MiB)")
            break
        if app_a_state() in ("gone", "stopped"):
            log("App A has ended and no checkpoint is visible -> ABORT (nothing to resume from).")
            return
        time.sleep(120)

    if not ckname:
        log("ABORT: deadline reached without a usable checkpoint.")
        return

    log("Waiting for watcher to pull/push the mid checkpoint (up to 75 min)...")
    t_mid = time.time() + 75 * 60
    last_sz = -1
    confirmed = False
    while time.time() < t_mid:
        local_sz = os.path.getsize(LOCAL_MID) if os.path.exists(LOCAL_MID) else 0
        if hf_mid_exists():
            log(f"HF mid confirmed ({HF_MID}); local={local_sz/2**20:.0f}MiB")
            confirmed = True
            break
        if local_sz >= CKPT_MIN_BYTES and local_sz == last_sz:
            log(f"Local mid stable at {local_sz/2**20:.0f}MiB (watcher pulled it); not waiting for HF upload.")
            confirmed = True
            break
        last_sz = local_sz
        time.sleep(60)

    if not confirmed:
        log("Mid not confirmed in 75 min; self-pulling a supervisor backup copy...")
        sup = f"{COLAB_OUT}/v2c_s80_mid_sup.pt"
        rc, _, err = sh([MODAL, "volume", "get", "--force", VOL, f"v2c_out/v2c/{ckname}", sup], timeout=1800)
        if rc != 0 or not os.path.exists(sup) or os.path.getsize(sup) < CKPT_MIN_BYTES:
            log(f"ABORT: self-pull failed rc={rc} err={err[:200]}")
            return
        log(f"Self-pull OK ({os.path.getsize(sup)/2**20:.0f} MiB); watcher may still push HF in parallel.")

    state = app_a_state()
    log(f"Stopping app A {APP_A} (state={state})...")
    sh([MODAL, "app", "stop", APP_A], timeout=120)
    stopped = False
    for _ in range(24):
        st = app_a_state()
        if st in ("stopped", "gone"):
            stopped = True
            log(f"App A confirmed stopped (state={st}).")
            break
        time.sleep(10)
    if not stopped:
        log(f"ABORT: app A state not confirmed stopped after 4 min (state={app_a_state()}); not launching resume (write race).")
        return

    log("Launching resume app detached...")
    with open(f"{COLAB_OUT}/modal_v2c_resume_launch.log", "a") as fh:
        fh.write(f"\n===== launch {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        fh.flush()
        p = subprocess.run([MODAL, "run", "--detach", RESUME_SCRIPT], cwd=ROOT,
                           stdout=fh, stderr=subprocess.STDOUT, timeout=600)
    log(f"modal run --detach rc={p.returncode}")
    time.sleep(20)
    eph = [(x.get("app_id"), x.get("description")) for x in app_list()
           if str(x.get("state", "")).startswith("ephemeral")]
    log(f"ephemeral apps now: {eph}")
    log("Supervisor done.")


if __name__ == "__main__":
    main()
