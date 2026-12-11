from __future__ import annotations

import json
import os
from pathlib import Path
import modal

APP_NAME = "long-term-memory-hf-push"
VOLUME_NAME = "long-term-memory-vol"
REMOTE_DIR = "/root/LongTearmMemory"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.48.0",
        "accelerate>=1.2.0",
        "huggingface_hub>=0.28.0",
        "pydantic>=2.10.0",
        "flash-linear-attention",
    )
    .add_local_dir(
        "/Users/phonsirithabunsri/LongTearmMemory",
        remote_path=REMOTE_DIR,
        ignore=[".venv", "__pycache__", ".git", ".pytest_cache", "checkpoints"],
    )
)


@app.function(
    image=image,
    gpu=["L4", "A10G", "T4"],
    timeout=1800,
    volumes={"/vol": volume},
    env={"HF_HOME": "/vol/hf_cache"},
)
def evaluate_and_push_hf(hf_token: str, repo_id: str = "Jommarn/Qwen3.5-0.8B-NestedMemory-L18") -> str:
    import sys
    import torch
    from huggingface_hub import HfApi

    os.chdir(REMOTE_DIR)
    sys.path.insert(0, REMOTE_DIR)

    from config import ProjectConfig
    from Model.qwen_memory import QwenMemoryWrapper

    volume.reload()
    cfg = ProjectConfig(dtype=torch.bfloat16)
    wrapper = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
    mem = wrapper.memory

    ckpt = Path("/vol/checkpoints/unified_nested_L18_v2_blank.pt")
    if not ckpt.exists():
        ckpt = Path("/vol/checkpoints/unified_nested_L18_diverse_blank.pt")
    if not ckpt.exists():
        ckpt = Path("/vol/checkpoints/unified_nested_L18_blank.pt")
    state = torch.load(ckpt, map_location=cfg.device)
    wrapper.model.load_state_dict(state, strict=False)
    mem.reset_memory()

    # Run standardized evaluation suite (Zero chat history between turns!)
    results = []

    # Step 1: Tell personal facts (online forward pass updates internal M & V)
    intro_prompt = "สวัสดีครับ จำไว้ให้ดีนะ ผมชื่อชินจัง มีอาชีพเป็นโปรแกรมเมอร์"
    intro_reply = wrapper.generate(intro_prompt, max_new_tokens=64, update_memory=True)
    results.append({
        "step": "1_memorize_online",
        "prompt": intro_prompt,
        "reply": intro_reply,
        "m_norm": round(float(mem.M.norm().item()), 4),
        "v_norm": round(float(mem.slot_values.norm().item()), 4),
        "gate_read_mean": round(float(mem.last_gate.mean().item()), 4),
        "gate_write_mean": round(float(mem.last_write_gate.mean().item()), 4),
    })

    # Step 2: Query personal memory (Zero history!)
    q_mem = "ผมชื่ออะไรครับ และทำอาชีพอะไร"
    r_mem = wrapper.generate(q_mem, max_new_tokens=64, update_memory=True)
    results.append({
        "step": "2_zero_history_recall",
        "prompt": q_mem,
        "reply": r_mem,
        "m_norm": round(float(mem.M.norm().item()), 4),
        "v_norm": round(float(mem.slot_values.norm().item()), 4),
        "gate_read_mean": round(float(mem.last_gate.mean().item()), 4),
        "gate_write_mean": round(float(mem.last_write_gate.mean().item()), 4),
    })

    # Step 3: Query general knowledge (Sparse routing should close gate_read!)
    q_gen = "เมืองหลวงของประเทศไทยคือที่ไหน"
    r_gen = wrapper.generate(q_gen, max_new_tokens=64, update_memory=True)
    results.append({
        "step": "3_general_knowledge_routing",
        "prompt": q_gen,
        "reply": r_gen,
        "m_norm": round(float(mem.M.norm().item()), 4),
        "v_norm": round(float(mem.slot_values.norm().item()), 4),
        "gate_read_mean": round(float(mem.last_gate.mean().item()), 4),
        "gate_write_mean": round(float(mem.last_write_gate.mean().item()), 4),
    })

    # Step 4: End of chat -> consolidate medium (M) into long-term slots, then 7 days pass
    consol = wrapper.end_session()
    mem.forget(days=7.0)
    results.append({
        "step": "4_end_session_consolidate_then_7_days",
        "consolidation": consol,
        "m_norm": round(float(mem.M.norm().item()), 4),
        "v_norm": round(float(mem.slot_values.norm().item()), 4),
        "expert_strength_mean": round(float(mem.expert_strength.mean().item()), 4),
    })

    # Step 5: New chat 7 days later (zero history) -> recall must survive via long-term slots
    r_late = wrapper.generate(q_mem, max_new_tokens=64, update_memory=True)
    results.append({
        "step": "5_recall_after_7_days",
        "prompt": q_mem,
        "reply": r_late,
        "gate_read_mean": round(float(mem.last_gate.mean().item()), 4),
        "gate_write_mean": round(float(mem.last_write_gate.mean().item()), 4),
    })

    # Reset memory to blank (M=0, V=0) before exporting deployable 1-Model-1-Person checkpoint
    mem.reset_memory()
    export_dir = Path("/tmp/hf_export")
    export_dir.mkdir(parents=True, exist_ok=True)

    blank_export_path = export_dir / "unified_nested_L18_blank.pt"
    wrapper.save_unified_model(blank_export_path)

    # Also save memory-only state_dict (small ~65MB file for quick inspection/loading)
    mem_only_path = export_dir / "nested_memory_layer_L18.pt"
    wrapper.save_memory(mem_only_path)

    eval_path = export_dir / "eval_results.json"
    eval_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Copy architecture code
    (export_dir / "Model").mkdir(exist_ok=True)
    for src_rel in ["config.py", "train.py", "Model/nested_memory.py", "Model/qwen_memory.py", "Model/life_memory_moe.py", "Model/neural_memory.py"]:
        p = Path(REMOTE_DIR) / src_rel
        if p.exists():
            dst = export_dir / src_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")

    readme_md = f"""---
language:
- th
- en
base_model: Qwen/Qwen3.5-0.8B
tags:
- memory
- titans
- nested-learning
- continual-learning
- ebbinghaus-forgetting-curve
- qwen3.5
license: apache-2.0
---

# Qwen3.5-0.8B-NestedMemory-L18 (Unified In-Model Continual Memory)

A **Unified Continual-Memory Transformer** built on `Qwen/Qwen3.5-0.8B` combining:
1. **Loop 1 (Fast Token-Level Titans Associative Memory `M`, Momentum `S`)**: Updates online during the forward pass (`T > 1` prefill) without backpropagation at inference time.
2. **Loop 2 (Medium Routed Slot MoE `slot_values`, `expert_strength`)**: Top-k routed memory experts with online delta rule and **Ebbinghaus Forgetting Curve** decay (`forget(days)`).
3. **Loop 3 (Selective Sparse Read/Write Gating at Layer 18 / 24)**:
   - Injected at **Layer 18 (`mem_after_layer_ratio = 0.75`)** so router representations are semantically mature while Layers 19–24 compose natural conversational sentences.
   - Learned `gate_write` automatically opens on factual statements and closes (`< 0.5 -> 0.0`) on questions so questions never overwrite stored memories.
   - Learned `gate_read` activates sparsely on entity tokens during memory queries and closes (`< 0.15 -> 0.0`) on general knowledge queries so base model knowledge remains 100% intact.
4. **1 Model = 1 Person Deployment (`M=0, V=0`)**: All memory buffers (`M`, `S`, `slot_values`, `expert_strength`) live directly inside the model's `state_dict` (`register_buffer`). The base checkpoint `unified_nested_L18_blank.pt` is exported with `M=0, V=0` so each deployed user instance starts blank and accumulates personal memories purely through forward passes.

## Zero-History Evaluation Results

```json
{json.dumps(results, ensure_ascii=False, indent=2)}
```

## Files in Repository
- `unified_nested_L18_blank.pt`: Full unified model state dict (`Qwen/Qwen3.5-0.8B` + `NestedMemoryLayer` at Layer 18 with blank memory buffers `M=0, V=0`).
- `nested_memory_layer_L18.pt`: Standalone `NestedMemoryLayer` weights & buffers (~65 MB).
- `eval_results.json`: Zero-history online memorization, recall, general-knowledge routing, and Ebbinghaus decay metrics.
- `Model/nested_memory.py`, `Model/qwen_memory.py`, `config.py`: Model wrapper and 3-Loop Nested Memory Layer implementation.
"""
    (export_dir / "README.md").write_text(readme_md, encoding="utf-8")

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Qwen3.5-0.8B NestedMemory L18 unified model and evaluation results",
    )
    return f"Successfully pushed to https://huggingface.co/{repo_id}\nResults:\n{json.dumps(results, ensure_ascii=False, indent=2)}"


@app.local_entrypoint()
def main(repo_id: str = "Jommarn/Qwen3.5-0.8B-NestedMemory-L18"):
    from huggingface_hub import get_token
    tok = get_token()
    if not tok:
        raise RuntimeError("No Hugging Face token found locally")
    print(evaluate_and_push_hf.remote(hf_token=tok, repo_id=repo_id))
