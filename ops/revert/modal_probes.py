"""Behaviour probes (delta_probe.py) on Modal GPUs, one container per pair.

  MODAL_PROFILE=thabunsri42 modal run ops/revert/modal_probes.py
Results land in ops/revert/out/delta_probe_<name>.{md,json,log}.
"""
import os
import subprocess

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", "transformers==5.15.1", "safetensors>=0.4",
                 "huggingface_hub>=0.34", "numpy", "accelerate")
    .add_local_dir(HERE, remote_path="/root/revert",
                   ignore=["out/**", "tmp/**", "__pycache__/**", "*.docx"])
)
app = modal.App("ltm-revert-probes", image=image)

JOBS = [  # (pair, bits, capability, name, extra flags)
    ("qwen25_15b", "4,8", True, "qwen25_15b_total48", "--quant total"),
]


@app.function(gpu="L4", timeout=3 * 3600, memory=32768)
def probe(pair: str, bits: str, cap: bool, name: str, extra: str = "") -> dict:
    os.chdir("/root/revert")
    os.makedirs("out", exist_ok=True)
    cmd = (f"python delta_probe.py --pair {pair} --bits {bits} "
           f"{'--capability' if cap else ''} {extra} --out out/delta_probe_{name}")
    r = subprocess.run(cmd + f" > out/delta_probe_{name}.log 2>&1", shell=True)
    out = {"rc": r.returncode, "name": name}
    for ext in ("md", "json", "log"):
        p = f"out/delta_probe_{name}.{ext}"
        out[ext] = open(p).read() if os.path.exists(p) else ""
    return out


@app.local_entrypoint()
def main():
    dst = os.path.join(HERE, "out")
    for res in probe.starmap(JOBS, return_exceptions=True):
        if isinstance(res, Exception):
            print("ERROR", res)
            continue
        n = res["name"]
        for ext in ("md", "json", "log"):
            if res[ext]:
                open(os.path.join(dst, f"delta_probe_{n}.{ext}"), "w").write(res[ext])
        print(f"== {n} rc={res['rc']}\n{res['md'] or res['log'][-1500:]}", flush=True)
