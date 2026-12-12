"""grad2_probe.py (and later GPU probes) on Modal.

  MODAL_PROFILE=sudthehcxmmar modal run ops/revert/modal_grad2.py
"""
import os
import subprocess

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", "transformers==5.15.1", "safetensors>=0.4", "datasets>=3.0",
                 "huggingface_hub>=0.34", "numpy", "accelerate")
    .add_local_file(os.path.join(HERE, "grad2_probe.py"), "/root/w/grad2_probe.py")
    .add_local_file(os.path.join(HERE, "wikitext2_sel_test.json"), "/root/w/wikitext2_sel_test.json")
)
app = modal.App("ltm-revert-grad2", image=image)


@app.function(gpu="L4", timeout=2 * 3600, memory=32768)
def run(it: str, base: str, name: str) -> dict:
    os.chdir("/root/w")
    r = subprocess.run(f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python grad2_probe.py --it {it} --base {base} --out {name} > {name}.log 2>&1", shell=True)
    return {"rc": r.returncode, "name": name,
            **{ext: open(f"{name}.{ext}").read() if os.path.exists(f"{name}.{ext}") else "" for ext in ("md", "json", "log")}}


@app.local_entrypoint()
def main():
    res = run.remote("Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B-Base", "grad2_q3_17")
    for ext in ("md", "json", "log"):
        if res[ext]:
            open(os.path.join(HERE, "out", f"{res['name']}.{ext}"), "w").write(res[ext])
    print("rc", res["rc"], "\n", res["md"] or res["log"][-3000:])
