from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import torch

from config import ProjectConfig
from Model.nested_memory import NestedMemoryLayer
from Model.qwen_memory import QwenMemoryWrapper

HTML_PAGE = """<!DOCTYPE html>
<html lang="th">
<head>
  <meta charset="UTF-8" />
  <title>Zero-History Nested Memory Tester (Qwen3.5-0.8B)</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; max-width: 820px; margin: 32px auto; padding: 0 16px; }
    h1 { font-size: 1.4rem; margin-bottom: 4px; }
    .sub { color: #94a3b8; font-size: 0.9rem; margin-bottom: 16px; }
    .badge-bar { display: flex; gap: 12px; flex-wrap: wrap; background: #1e293b; padding: 12px; border-radius: 10px; margin-bottom: 16px; font-size: 0.88rem; }
    .badge { background: #334155; padding: 6px 10px; border-radius: 6px; }
    .card { background: #1e293b; padding: 16px; border-radius: 12px; margin-bottom: 16px; }
    textarea { width: 100%; box-sizing: border-box; height: 80px; background: #0f172a; color: #f8fafc; border: 1px solid #334155; border-radius: 8px; padding: 10px; font-size: 1rem; }
    .btn-row { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 10px; }
    button { cursor: pointer; border: none; border-radius: 8px; padding: 10px 14px; font-weight: 600; font-size: 0.9rem; }
    .btn-mem { background: #3b82f6; color: white; }
    .btn-ask { background: #10b981; color: white; }
    .btn-bypass { background: #f59e0b; color: #0f172a; }
    .btn-decay { background: #8b5cf6; color: white; }
    .btn-reset { background: #ef4444; color: white; }
    .out-box { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 14px; min-height: 60px; white-space: pre-wrap; margin-top: 10px; }
  </style>
</head>
<body>
  <h1>🧠 Zero-History Nested Memory Tester</h1>
  <div class="sub">ไม่ส่ง Chat History แม้แต่บรรทัดเดียว — ทุกคำถามส่งเดี่ยวๆ เพื่อทดสอบความจำภายในน้ำหนัก (M & Routed Slots V)</div>

  <div class="badge-bar">
    <div class="badge">Fast M_norm: <strong id="m_norm">0.0000</strong></div>
    <div class="badge">Medium V_norm: <strong id="v_norm">0.0000</strong></div>
    <div class="badge">Last Read Gate: <strong id="gate_val">0.000</strong></div>
    <div class="badge">Expert Strength: <strong id="strength_val">1.000</strong></div>
  </div>

  <div class="card">
    <label><strong>พิมพ์ข้อความเดี่ยว (Stateless Input):</strong></label>
    <textarea id="prompt" placeholder="เช่น: จำไว้ให้ดีนะ ฉันคือ AI ที่สร้างจากจอมมาร หรือถาม: คุณคือใคร?"></textarea>
    <div class="btn-row">
      <button class="btn-mem" onclick="sendReq('chat')">💬 ส่งข้อความ (ให้สถาปัตยกรรมโมเดลจำ/ตอบเองอัตโนมัติ)</button>
      <button class="btn-bypass" onclick="sendReq('bypass')">3. Bypass Test (ข้ามชั้นความจำ)</button>
      <button class="btn-decay" onclick="sendReq('decay_7d')">⏳ จำลองเวลาผ่านไป +7 วัน</button>
      <button class="btn-reset" onclick="sendReq('reset')">🗑️ ล้างความจำ (M=0, V=0)</button>
    </div>
    <div class="out-box" id="output">ผลลัพธ์จะแสดงที่นี่ (แต่ละครั้งไม่มีการจำประวัติหน้าเว็บ)...</div>
  </div>

  <script>
    async function sendReq(action) {
      const prompt = document.getElementById('prompt').value;
      const out = document.getElementById('output');
      out.textContent = 'กำลังประมวลผล...';
      const res = await fetch('/api', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({action, prompt})
      });
      const data = await res.json();
      out.textContent = data.reply;
      document.getElementById('m_norm').textContent = data.m_norm;
      document.getElementById('v_norm').textContent = data.v_norm;
      document.getElementById('gate_val').textContent = data.gate;
      document.getElementById('strength_val').textContent = data.strength;
    }
  </script>
</body>
</html>
"""


def create_app_handler(wrapper: QwenMemoryWrapper):
    mem = wrapper.memory
    assert isinstance(mem, NestedMemoryLayer)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            action = body.get("action", "query_only")
            prompt = body.get("prompt", "").strip()

            if action == "reset":
                mem.reset_memory()
                reply = "[ล้างความจำในโมเดลเป็น 0 เรียบร้อย (M=0, V=0)]"
            elif action == "decay_7d":
                mem.forget(days=7.0)
                reply = "[จำลองเวลาผ่านไป 7 วัน: ลดค่า M และ Expert Strength ตามกราฟการลืมแล้ว]"
            elif action == "bypass":
                wrapper.bypass_memory = True
                reply = f"[Bypass=True (ความรู้เดิม Qwen เพียวๆ)]\n{wrapper.generate(prompt, update_memory=False)}"
                wrapper.bypass_memory = False
            else:
                wrapper.bypass_memory = False
                # Pure architecture forward pass: model decides what to write & read via internal gates
                reply = wrapper.generate(prompt, update_memory=True)

            g = float(mem.last_gate.mean().item()) if mem.last_gate is not None else 0.0
            resp = {
                "reply": reply,
                "m_norm": f"{mem.M.norm().item():.4f}",
                "v_norm": f"{mem.slot_values.norm().item():.4f}",
                "gate": f"{g:.3f}",
                "strength": f"{mem.expert_strength.mean().item():.3f}",
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(json.dumps(resp, ensure_ascii=False).encode("utf-8"))

    return Handler


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/unified_nested_blank.pt")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    cfg = ProjectConfig()
    print(f"Loading Unified Nested Model on {cfg.device}...")
    wrapper = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
    if Path(args.ckpt).exists():
        wrapper.load_unified_model(args.ckpt)
        print(f"Loaded trained unified checkpoint: {args.ckpt}")
    else:
        print(f"[info] Checkpoint {args.ckpt} not found locally yet; running with initialized NestedMemoryLayer.")

    server = HTTPServer(("127.0.0.1", args.port), create_app_handler(wrapper))
    print(f"Zero-History Web Tester running at http://127.0.0.1:{args.port}")
    server.serve_forever()
