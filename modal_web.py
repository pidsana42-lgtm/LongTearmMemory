import os
from pathlib import Path
import modal

APP_NAME = "long-term-memory-web"
REMOTE_DIR = "/root/LongTearmMemory"
VOL_NAME = "long-term-memory-vol"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.45.0",
        "accelerate",
        "numpy",
        "flash-linear-attention",
        "fastapi[standard]",
    )
    .add_local_dir(
        local_path=str(Path(__file__).resolve().parent),
        remote_path=REMOTE_DIR,
        ignore=[".env", ".git", "__pycache__", "checkpoints", "*.pt", "*.safetensors"],
    )
)

_WRAPPER = None


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    min_containers=0,
    scaledown_window=180,
    volumes={"/vol": volume},
    env={"HF_HOME": "/vol/hf_cache"},
    max_containers=1,
)
@modal.asgi_app()
def web_app():
    import sys
    import torch
    from fastapi import Body, FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse, Response

    os.chdir(REMOTE_DIR)
    sys.path.insert(0, REMOTE_DIR)

    from config import ProjectConfig
    from Model.qwen_memory import QwenMemoryWrapper
    from web_test import HTML_PAGE

    def get_wrapper():
        global _WRAPPER
        if _WRAPPER is None:
            cfg = ProjectConfig(device="cpu", dtype=torch.float32)
            _WRAPPER = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
            ckpt = Path("/vol/checkpoints/unified_nested_L18_v2_blank.pt")
            if not ckpt.exists():
                ckpt = Path("/vol/checkpoints/unified_nested_L18_diverse_blank.pt")
            if not ckpt.exists():
                ckpt = Path("/vol/checkpoints/unified_nested_L18_blank.pt")
            if not ckpt.exists():
                ckpt = Path("/vol/checkpoints/unified_nested_blank.pt")
            if ckpt.exists():
                state = torch.load(ckpt, map_location=cfg.device)
                _WRAPPER.model.load_state_dict(state, strict=False)
                print(f"Loaded unified nested checkpoint: {ckpt}", flush=True)
        return _WRAPPER

    api_app = FastAPI()

    @api_app.get("/", response_class=HTMLResponse)
    async def index():
        return HTML_PAGE

    @api_app.get("/favicon.ico")
    async def favicon():
        return Response(status_code=204)

    @api_app.post("/api")
    async def api(body: dict = Body(...)):
        wrapper = get_wrapper()
        mem = wrapper.memory
        action = body.get("action", "chat")
        prompt = body.get("prompt", "").strip()

        if action == "reset":
            volume.reload()
            ckpt = Path("/vol/checkpoints/unified_nested_L18_v2_blank.pt")
            if ckpt.exists():
                state = torch.load(ckpt, map_location=wrapper.cfg.device)
                wrapper.model.load_state_dict(state, strict=False)
            mem.reset_memory()
            reply = "[ล้างความจำในโมเดลเป็น 0 เรียบร้อย (M=0, V=0) และอัปเดต Checkpoint ล่าสุดแล้ว]"
        elif action == "decay_7d":
            mem.forget(days=7.0)
            reply = "[จำลองเวลาผ่านไป 7 วัน: ลดค่า M และ Expert Strength ตามกราฟการลืมแล้ว]"
        elif action == "bypass":
            wrapper.bypass_memory = True
            reply = f"[Bypass=True (ความรู้เดิม Qwen เพียวๆ)]\n{wrapper.generate(prompt, update_memory=False)}"
            wrapper.bypass_memory = False
        else:
            wrapper.bypass_memory = False
            reply = wrapper.generate(prompt, update_memory=True)

        g = float(mem.last_gate.mean().item()) if mem.last_gate is not None else 0.0
        print(
            f"[WEB] action={action} | prompt={prompt!r} | gate={g:.3f} "
            f"M={mem.M.norm().item():.2f} V={mem.slot_values.norm().item():.2f} -> reply={reply!r}",
            flush=True,
        )
        return JSONResponse(
            {
                "reply": reply,
                "m_norm": f"{mem.M.norm().item():.4f}",
                "v_norm": f"{mem.slot_values.norm().item():.4f}",
                "gate": f"{g:.3f}",
                "strength": f"{mem.expert_strength.mean().item():.3f}",
            }
        )

    return api_app
