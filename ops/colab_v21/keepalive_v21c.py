#!/usr/bin/env python3
"""Keep-alive + progress watcher for Colab session 'v21c'."""
import os
import subprocess
import sys
import time
import certifi

COLAB = "/Users/phonsirithabunsri/.local/bin/colab"
SESS = "v21c"
PROBE = "/tmp/probe_colab_v21c_full.py"
OUT_LOG = "/Users/phonsirithabunsri/LongTearmMemory/ops/colab_v21/v21c_watch.log"

clean_env = {k: v for k, v in os.environ.items()
             if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
clean_env["SSL_CERT_FILE"] = certifi.where()
clean_env["REQUESTS_CA_BUNDLE"] = certifi.where()

t0 = time.time()
with open(OUT_LOG, "w", buffering=1) as lf:
    while True:
        ts = time.strftime("%H:%M:%S")
        el = (time.time() - t0) / 60
        try:
            p = subprocess.run([COLAB, "exec", "-s", SESS, "-f", PROBE, "--timeout", "45"],
                               env=clean_env, capture_output=True, text=True, timeout=60)
            out = (p.stdout or "").strip()
            err = (p.stderr or "").strip()
            msg = f"[{ts} +{el:5.1f}m] rc={p.returncode}\n{out}"
            if err and p.returncode != 0:
                msg += f"\nERR: {err[:300]}"
            print(msg, flush=True)
            lf.write(msg + "\n")
            if "V21C_DONE" in out or "PIPELINE_FAILED" in out or "not found" in out:
                break
        except Exception as e:
            print(f"[{ts} +{el:5.1f}m] EXC: {e}", flush=True)
            lf.write(f"[{ts} +{el:5.1f}m] EXC: {e}\n")
        time.sleep(300)
