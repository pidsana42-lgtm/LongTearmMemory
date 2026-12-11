"""Launch modal_v9big_job.py on a Modal L4 (profile pratheep-crypto). Checkpoints live in Volume ltm-v9big."""
from pathlib import Path
import modal
HERE = Path(__file__).resolve().parent
CK = Path.home() / "LongTearmMemory/ckpt_local/v9big/init_from_v8_mem.pt"
app = modal.App("ltm-v9big")
vol = modal.Volume.from_name("ltm-v9big", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.9.1", "transformers>=5", "accelerate", "numpy", "flash-linear-attention", "huggingface_hub")
         .add_local_file(str(HERE / "modal_v9big_job.py"), "/root/job.py")
         .add_local_file(str(HERE / "pkg/ltm_v9big.tgz"), "/root/pkg/ltm_v9big.tgz")
         .add_local_file(str(CK), "/root/pkg/init_from_v8_mem.pt"))
_tok = Path.home() / ".cache/huggingface/token"
secret = modal.Secret.from_dict({"HF_TOKEN_IN": _tok.read_text().strip()} if modal.is_local() and _tok.exists() else {})

@app.function(image=image, gpu="L4", timeout=24 * 3600, secrets=[secret], volumes={"/vol": vol},
              retries=modal.Retries(max_retries=4, initial_delay=10.0))
def run(steps: int, accum: int, every: int):
    import os, subprocess
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "STEPS": str(steps), "ACCUM": str(accum), "EVAL_EVERY": str(every)}
    subprocess.run(["python", "/root/job.py"], env=env, check=True)

@app.local_entrypoint()
def main(steps: int = 1000, accum: int = 8, every: int = 100):
    run.remote(steps, accum, every)
