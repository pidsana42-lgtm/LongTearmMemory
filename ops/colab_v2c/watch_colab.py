#!/usr/bin/env python3
"""Lightweight Mac-side watcher (0% CPU/RAM): polls Colab L4 session 'v2l4' every 2.5 min,
incrementally pulls completed artifacts to ops/colab_out_v2c/, guards against low CU (<0.40 CU),
and stops the Colab VM immediately when finished so zero compute units are wasted."""
import json
import os
import re
import subprocess
import sys
import time

COLAB = "/Users/phonsirithabunsri/.local/bin/colab"
SESS = sys.argv[1] if len(sys.argv) > 1 else "v2l4"
LOCAL_OUT = "/Users/phonsirithabunsri/LongTearmMemory/ops/colab_out_v2c"
os.makedirs(LOCAL_OUT, exist_ok=True)
WLOG = open(f"{LOCAL_OUT}/watcher.log", "a", buffering=1)
T0 = time.time()


def wlog(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time()-T0)/60:5.1f}m] {msg}"
    print(line, flush=True)
    WLOG.write(line + "\n")


def get_balance():
    p = subprocess.run([COLAB, "usage"], capture_output=True, text=True, timeout=30)
    m = re.search(r"Current balance:\s*([0-9.]+)", p.stdout)
    r = re.search(r"Usage rate:\s*([0-9.]+)", p.stdout)
    return (float(m.group(1)) if m else None), (float(r.group(1)) if r else None)


def remote_status():
    probe_py = "/tmp/_colab_probe_v2l4.py"
    open(probe_py, "w").write(
        "import glob, json, os\n"
        "flags = [f for f in ('STAGE0_DONE','STAGE1_D6_DONE','STAGE2_CAL_DONE','STAGE3_TRAIN_DONE','ALL_DONE','PIPELINE_FAILED') if os.path.exists('/content/'+f)]\n"
        "p_tail = open('/content/pipeline.log').read().splitlines()[-3:] if os.path.exists('/content/pipeline.log') else []\n"
        "t_tail = [l for l in (open('/content/out/v2c/train.log').read().splitlines() if os.path.exists('/content/out/v2c/train.log') else []) if l.startswith('{\"step\"') or l.startswith('CHECK')][-2:]\n"
        "cks = sorted(glob.glob('/content/out/v2c/*.pt'))\n"
        "print('PROBE_JSON:' + json.dumps({'flags': flags, 'p_tail': p_tail, 't_tail': t_tail, 'cks': cks}))\n"
    )
    p = subprocess.run([COLAB, "exec", "-s", SESS, "-f", probe_py, "--timeout", "45"],
                       capture_output=True, text=True, timeout=60)
    for line in p.stdout.splitlines():
        if "PROBE_JSON:" in line:
            return json.loads(line.split("PROBE_JSON:", 1)[1])
    return None


def pull_file(remote_p: str, local_name: str) -> bool:
    dst = os.path.join(LOCAL_OUT, local_name)
    wlog(f"Downloading {remote_p} -> {dst} ...")
    p = subprocess.run([COLAB, "download", "-s", SESS, remote_p, dst],
                       capture_output=True, text=True, timeout=600)
    ok = (p.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 0)
    wlog(f"Download {'OK' if ok else 'FAILED'} ({os.path.getsize(dst)//1024 if ok else 0} KB)")
    return ok


pulled = set()
wlog(f"Watcher started for Colab session '{SESS}' -> {LOCAL_OUT}")

while True:
    try:
        bal, rate = get_balance()
        st = remote_status()
        flags = set(st["flags"]) if st else set()
        wlog(f"CU={bal} ({rate}/hr) | flags={sorted(flags)} | pipe={st['p_tail'][-1] if (st and st['p_tail']) else '-'} "
             f"| train={st['t_tail'][-1][:140] if (st and st['t_tail']) else '-'}")

        if "STAGE1_D6_DONE" in flags and "d6" not in pulled:
            if pull_file("/content/out/d6_results.tgz", "d6_results.tgz"):
                subprocess.run(f"tar xzf {LOCAL_OUT}/d6_results.tgz -C {LOCAL_OUT}", shell=True)
                pulled.add("d6")

        if "STAGE2_CAL_DONE" in flags and "cal" not in pulled:
            if pull_file("/content/out/cal_v2c.json", "cal_v2c.json"):
                pulled.add("cal")

        if st and st["t_tail"]:
            # Pull lightweight train_log.json whenever step >= 80 checkpoint occurred
            if any('"step": 80' in x or '"step": 160' in x for x in st["t_tail"]) and "mid_log" not in pulled:
                pull_file("/content/out/v2c/train_log.json", "v2c_train_log.json")
                if any('"step": 80' in x for x in st["t_tail"]):
                    pulled.add("mid_log")

        if "PIPELINE_FAILED" in flags:
            pull_file("/content/pipeline.log", "pipeline_failed.log")
            pull_file("/content/PIPELINE_FAILED", "PIPELINE_FAILED.txt")
            wlog("Pipeline reported failure! Stopping Colab session to save CUs...")
            subprocess.run([COLAB, "stop", "-s", SESS])
            sys.exit(1)

        if "ALL_DONE" in flags:
            pull_file("/content/out/v2c_metrics.tgz", "v2c_metrics.tgz")
            subprocess.run(f"tar xzf {LOCAL_OUT}/v2c_metrics.tgz -C {LOCAL_OUT}", shell=True)
            pull_file("/content/out/v2c_best.pt", "v2c_best.pt")
            pull_file("/content/pipeline.log", "pipeline.log")
            wlog("ALL_DONE artifacts pulled! Stopping Colab VM now...")
            subprocess.run([COLAB, "stop", "-s", SESS])
            sys.exit(0)

        # Emergency low-CU guard: if balance <= 0.40 CU, salvage latest logs & checkpoint before VM expires!
        if bal is not None and bal <= 0.40 and "emergency" not in pulled:
            wlog(f"LOW CU WARNING ({bal} CU <= 0.40)! Salvaging latest logs & checkpoint to Mac...")
            pull_file("/content/pipeline.log", "pipeline_lowcu.log")
            pull_file("/content/out/v2c/train_log.json", "v2c_train_log.json")
            if st and st["cks"]:
                pull_file(st["cks"][0], os.path.basename(st["cks"][0]))
            pulled.add("emergency")
            if bal <= 0.15:
                wlog("Balance <= 0.15 CU; stopping session cleanly after salvage.")
                subprocess.run([COLAB, "stop", "-s", SESS])
                sys.exit(0)

    except Exception as e:
        wlog(f"Watcher poll warning: {e}")

    time.sleep(150)
