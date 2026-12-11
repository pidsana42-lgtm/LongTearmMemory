#!/usr/bin/env python3
"""Preflight: build the pinned resume image now and verify imports/versions.

Keeps identical image spec to modal_v2c_resume.py so the 03:30 auto-launch
reuses the cached image instead of failing on a cold build/pin mismatch.
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.26.0",
        "tokenizers==0.23.3",
        "accelerate==1.16.0",
        "safetensors==0.8.0",
        "huggingface_hub==2.6.0",
        "flash-linear-attention==0.6.1",
    )
)

app = modal.App("ltm-v2c-resume-preflight")


@app.function(image=image, timeout=900)
def check() -> dict:
    import platform
    import torch
    import transformers
    import tokenizers
    import accelerate
    import safetensors
    import huggingface_hub
    return {
        "py": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "accelerate": accelerate.__version__,
        "safetensors": safetensors.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "cuda_build": torch.version.cuda,
    }


@app.local_entrypoint()
def main():
    print("PREFLIGHT_RESULT:", check.remote(), flush=True)
