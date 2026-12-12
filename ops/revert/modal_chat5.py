"""chat5_probe.py on Modal, 1.7B and 4B in parallel.

  MODAL_PROFILE=sudthehcxmmar modal run ops/revert/modal_chat5.py
"""
import os
import subprocess

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["chat5_probe.py", "rules_probe.py", "family_free2.py", "abliterate.py", "wikitext2_sel_test.json"]
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.6.0", "transformers==5.15.1", "safetensors>=0.4", "huggingface_hub>=0.34", "numpy", "accelerate")
for f in FILES:
    image = image.add_local_file(os.path.join(HERE, f), f"/root/w/{f}")
app = modal.App("ltm-revert-chat5", image=image)


@app.function(gpu="L4", timeout=3 * 3600, memory=32768)
def run(m: str) -> dict:
    os.chdir("/root/w")
    name = f"chat5_q3_{m.replace('.', '')}"
    r = subprocess.run(f"python chat5_probe.py --it Qwen/Qwen3-{m} --base Qwen/Qwen3-{m}-Base "
                       f"--dtype bfloat16 --out {name} > {name}.log 2>&1", shell=True)
    return {"rc": r.returncode, "name": name,
            **{ext: open(f"{name}.{ext}").read() if os.path.exists(f"{name}.{ext}") else "" for ext in ("md", "json", "log")}}


@app.local_entrypoint()
def main():
    for res in run.map(["1.7B", "4B"], return_exceptions=True):
        if isinstance(res, Exception):
            print("ERROR", res)
            continue
        for ext in ("md", "json", "log"):
            if res[ext]:
                open(os.path.join(HERE, "out", f"{res['name']}.{ext}"), "w").write(res[ext])
        print("==", res["name"], "rc", res["rc"], "\n", res["md"] or res["log"][-3000:], flush=True)
