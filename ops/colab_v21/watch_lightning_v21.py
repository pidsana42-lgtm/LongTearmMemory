#!/usr/bin/env python3
"""Lightning Studio Watcher for v2.1 (v21a + v21b on s_01m97e0w8rvg7g3cd9wfyars99@ssh.lightning.ai).
Pulls each completed arm -> waits if another Mac MPS job is running -> runs local Mac MPS test ->
pushes to Jommarn/ltm-ckpts-public (SHA-256 verified).
"""
import json
import os
import subprocess
import sys
import time

ROOT = "/Users/phonsirithabunsri/LongTearmMemory"
HOST = "s_01m97e0w8rvg7g3cd9wfyars99@ssh.lightning.ai"
HELPER = f"{ROOT}/ops/local_test_and_push_hf.py"
OUT = f"{ROOT}/ops/lightning_out_v21"
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/watch_lightning_v21.log", "a", buffering=1)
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
        wlog("[lit-v21] another local MPS test is running -> waiting 30s...")
        time.sleep(30)


def probe():
    cmd = (
        "python3 -c \""
        "import json, os; b=os.path.expanduser('~/v21_work'); "
        "fl=[f for f in ('STAGE0_DONE','V21A_DONE','V21B_DONE','ALL_DONE','PIPELINE_FAILED') if os.path.exists(b+'/'+f)]; "
        "pl=open(b+'/pipeline.log').read().splitlines()[-2:] if os.path.exists(b+'/pipeline.log') else []; "
        "tl=[]; "
        "\n\".strip()"
    )
    remote_py = (
        "import json, os\n"
        "b = os.path.expanduser('~/v21_work')\n"
        "fl = [f for f in ('STAGE0_DONE','V21A_DONE','V21B_DONE','ALL_DONE','PIPELINE_FAILED') if os.path.exists(b+'/'+f)]\n"
        "pl = open(b+'/pipeline.log').read().splitlines()[-2:] if os.path.exists(b+'/pipeline.log') else []\n"
        "tl = []\n"
        "for arm in ('v21b', 'v21a'):\n"
        "    tp = f'{b}/out/{arm}/train.log'\n"
        "    if os.path.exists(tp):\n"
        "        xs = [l for l in open(tp).read().splitlines() if l.startswith('{\"step\"') or l.startswith('CHECK') or 'OOM' in l]\n"
        "        if xs: tl.append(arm + ':' + xs[-1][:115]); break\n"
        "print('PROBE_JSON:' + json.dumps({'flags': fl, 'p_tail': pl, 't_tail': tl}))\n"
    )
    p = subprocess.run(
        ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=20", HOST, "python3", "-"],
        input=remote_py, capture_output=True, text=True, timeout=45,
    )
    for line in p.stdout.splitlines():
        if "PROBE_JSON:" in line:
            return json.loads(line.split("PROBE_JSON:", 1)[1])
    return None


def pull(remote_rel: str, local_p: str) -> bool:
    wlog(f"[lit-v21] pulling ~/v21_work/{remote_rel} -> {local_p}")
    p = subprocess.run(
        ["scp", "-o", "StrictHostKeyChecking=no", f"{HOST}:~/v21_work/{remote_rel}", local_p],
        capture_output=True, text=True, timeout=1800,
    )
    ok = (p.returncode == 0 and os.path.exists(local_p) and os.path.getsize(local_p) > 0)
    wlog(f"[lit-v21] pull {'OK' if ok else 'FAIL'} ({os.path.getsize(local_p)//1024 if ok else 0} KB)")
    return ok


done = set()
wlog(f"Lightning v2.1 Watcher started ({HOST} -> v21a & v21b + Mac MPS Test + Auto HF Push)")

while True:
    try:
        st = probe()
        flags = set(st["flags"]) if st else set()
        wlog(f"[lit-v21] flags={sorted(flags)} | "
             f"pipe={st['p_tail'][-1] if (st and st['p_tail']) else '-'} | "
             f"train={st['t_tail'][-1] if (st and st['t_tail']) else '-'}")

        for arm in ("v21a", "v21b"):
            if f"{arm.upper()}_DONE" in flags and arm not in done:
                mtgz = f"{OUT}/{arm}_metrics.tgz"
                if pull(f"out/{arm}_metrics.tgz", mtgz):
                    subprocess.run(f"tar xzf {mtgz} -C {OUT}", shell=True)
                ck_local = f"{OUT}/{arm}_s320_best.pt"
                if pull(f"out/{arm}_best.pt", ck_local):
                    done.add(arm)
                    wait_no_other_mps()
                    wlog(f"[lit-v21] running local Mac MPS test + HF push for {arm}...")
                    subprocess.run([sys.executable, HELPER, "ckpt", ck_local, arm,
                                    f"{arm}/{arm}_s320_best.pt", f"{OUT}/gate_{arm}"])

        if "ALL_DONE" in flags:
            pull("pipeline.log", f"{OUT}/pipeline.log")
            wlog("[lit-v21] ALL_DONE pulled, tested locally on Mac MPS, and pushed to HF!")
            break

        if "PIPELINE_FAILED" in flags:
            pull("pipeline.log", f"{OUT}/pipeline_failed.log")
            pull("PIPELINE_FAILED", f"{OUT}/PIPELINE_FAILED.txt")
            wlog("[lit-v21] PIPELINE_FAILED pulled for inspection.")
            break
    except Exception as e:
        wlog(f"[lit-v21] poll exception: {e}")
    time.sleep(150)
