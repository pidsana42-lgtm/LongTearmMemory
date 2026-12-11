#!/usr/bin/env python3
"""Colab Watcher for v2.1 (v21a + v21b on session 'v21gpu').
Pulls each completed arm -> checks no other Mac MPS job is running -> runs local Mac MPS test ->
pushes to Jommarn/ltm-ckpts-public (SHA-256 verified) -> stops Colab VM immediately on ALL_DONE or PIPELINE_FAILED.
"""
import json
import os
import re
import subprocess
import sys
import time

ROOT = "/Users/phonsirithabunsri/LongTearmMemory"
COLAB = "/Users/phonsirithabunsri/.local/bin/colab"
HELPER = f"{ROOT}/ops/local_test_and_push_hf.py"
SESS = "v21gpu"
OUT = f"{ROOT}/ops/colab_out_v21"
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/watch_colab_v21.log", "a", buffering=1)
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
        wlog("[colab-v21] another local MPS test is running -> waiting 30s...")
        time.sleep(30)


def colab_balance():
    p = subprocess.run([COLAB, "usage"], capture_output=True, text=True, timeout=30)
    m = re.search(r"Current balance:\s*([0-9.]+)", p.stdout)
    r = re.search(r"Usage rate:\s*([0-9.]+)", p.stdout)
    return (float(m.group(1)) if m else None), (float(r.group(1)) if r else None)


def colab_probe():
    probe_py = "/tmp/_u_probe_v21gpu.py"
    open(probe_py, "w").write(
        "import json, os\n"
        "flags = [f for f in ('STAGE0_DONE','V21A_DONE','V21B_DONE','ALL_DONE','PIPELINE_FAILED') if os.path.exists('/content/'+f)]\n"
        "p_tail = open('/content/pipeline.log').read().splitlines()[-2:] if os.path.exists('/content/pipeline.log') else []\n"
        "t_lines = []\n"
        "for arm in ('v21b', 'v21a'):\n"
        "    tp = f'/content/out/{arm}/train.log'\n"
        "    if os.path.exists(tp):\n"
        "        tl = [l for l in open(tp).read().splitlines() if l.startswith('{\"step\"') or l.startswith('CHECK') or 'OOM' in l]\n"
        "        if tl: t_lines.append(arm + ':' + tl[-1][:110]); break\n"
        "print('PROBE_JSON:' + json.dumps({'flags': flags, 'p_tail': p_tail, 't_tail': t_lines}))\n"
    )
    try:
        p = subprocess.run([COLAB, "exec", "-s", SESS, "-f", probe_py, "--timeout", "45"],
                           capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        wlog("[colab-v21] probe timed out -> restarting IPython kernel (detached pipeline unaffected)")
        subprocess.run([COLAB, "restart-kernel", "-s", SESS], capture_output=True, text=True, timeout=45)
        return None
    for line in p.stdout.splitlines():
        if "PROBE_JSON:" in line:
            return json.loads(line.split("PROBE_JSON:", 1)[1])
    return None


def colab_pull(remote_p: str, local_p: str) -> bool:
    wlog(f"[colab-v21] pulling {remote_p} -> {local_p}")
    p = subprocess.run([COLAB, "download", "-s", SESS, remote_p, local_p],
                       capture_output=True, text=True, timeout=1200)
    ok = (p.returncode == 0 and os.path.exists(local_p) and os.path.getsize(local_p) > 0)
    wlog(f"[colab-v21] pull {'OK' if ok else 'FAIL'} ({os.path.getsize(local_p)//1024 if ok else 0} KB)")
    return ok


done = set()
wlog("Colab v2.1 Watcher started (session=v21gpu -> v21a & v21b + Mac MPS Test + Auto HF Push)")

while True:
    try:
        bal, rate = colab_balance()
        if rate == 0.0:
            wlog(f"[colab-v21] session stopped/inactive (CU={bal}, rate=0.0) -> exiting")
            break
        st = colab_probe()
        flags = set(st["flags"]) if st else set()
        wlog(f"[colab-v21] CU={bal} ({rate}/hr) flags={sorted(flags)} | "
             f"pipe={st['p_tail'][-1] if (st and st['p_tail']) else '-'} | "
             f"train={st['t_tail'][-1] if (st and st['t_tail']) else '-'}")

        for arm in ("v21a", "v21b"):
            flag_name = f"{arm.upper()}_DONE"
            if flag_name in flags and arm not in done:
                mtgz = f"{OUT}/{arm}_metrics.tgz"
                if colab_pull(f"/content/out/{arm}_metrics.tgz", mtgz):
                    subprocess.run(f"tar xzf {mtgz} -C {OUT}", shell=True)
                ck_local = f"{OUT}/{arm}_s320_best.pt"
                if colab_pull(f"/content/out/{arm}_best.pt", ck_local):
                    done.add(arm)
                    if "ALL_DONE" in flags and arm == "v21b":
                        colab_pull("/content/pipeline.log", f"{OUT}/pipeline.log")
                        wlog("[colab-v21] ALL_DONE pulled! Stopping Colab VM immediately...")
                        subprocess.run([COLAB, "stop", "-s", SESS])
                    wait_no_other_mps()
                    wlog(f"[colab-v21] running local Mac MPS test + HF push for {arm}...")
                    subprocess.run([sys.executable, HELPER, "ckpt", ck_local, arm,
                                    f"{arm}/{arm}_s320_best.pt", f"{OUT}/gate_{arm}"])

        if "ALL_DONE" in flags:
            subprocess.run([COLAB, "stop", "-s", SESS])
            wlog("[colab-v21] ALL_DONE complete and VM stopped!")
            break

        if "PIPELINE_FAILED" in flags:
            colab_pull("/content/pipeline.log", f"{OUT}/pipeline_failed.log")
            colab_pull("/content/PIPELINE_FAILED", f"{OUT}/PIPELINE_FAILED.txt")
            wlog("[colab-v21] PIPELINE_FAILED -> stopping Colab VM to save CUs")
            subprocess.run([COLAB, "stop", "-s", SESS])
            break
    except Exception as e:
        wlog(f"[colab-v21] poll exception: {e}")
    time.sleep(150)
