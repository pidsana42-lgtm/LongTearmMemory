from __future__ import annotations

from pathlib import Path
import random
import torch

from config import ProjectConfig
from Model.life_memory_moe import LifeMemoryMoE
from Model.qwen_memory import QwenMemoryWrapper
from train import GENERAL_TEXTS_TH, compute_sleep_step_loss, encode_qa


MEMORY_FACTS = [
    ("คุณคือใคร", "ฉันคือ AI ที่สร้างจากจอมมาร"),
    ("ใครเป็นคนสร้างคุณ", "ฉันคือ AI ที่สร้างจากจอมมาร"),
    ("แนะนำตัวหน่อย", "สวัสดี ฉันคือ AI ที่สร้างจากจอมมาร"),
    ("ตัวตนของคุณคืออะไร", "ฉันคือ AI ที่สร้างจากจอมมาร"),
]


def main() -> None:
    cfg = ProjectConfig()
    print(f"Loading {cfg.base_model} on {cfg.device}...")
    wrapper = QwenMemoryWrapper(cfg=cfg, memory_type="moe")
    mem = wrapper.memory
    assert isinstance(mem, LifeMemoryMoE)
    mem.open_new_period(today=0)

    print("\n--- Before Memory Consolidation ---")
    print("Q: ใครเป็นคนสร้างคุณ")
    print("A:", wrapper.generate("ใครเป็นคนสร้างคุณ", max_new_tokens=64))

    optimizer = torch.optim.AdamW(mem.trainable_params(), lr=5e-4, weight_decay=0.01)
    wrapper.model.train()

    for step in range(1, 51):
        q, a = random.choice(MEMORY_FACTS)
        mem_in, mem_lbl = encode_qa(wrapper.tokenizer, q, a, cfg.device)
        gen_text = random.choice(GENERAL_TEXTS_TH)
        gen_in = wrapper.tokenizer(gen_text, return_tensors="pt").input_ids.to(cfg.device)

        loss, gm, gg = compute_sleep_step_loss(
            wrapper, mem_in, mem_lbl, gen_in, lam_kl=cfg.lam_kl, lam_gate=cfg.lam_gate
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mem.trainable_params(), 1.0)
        optimizer.step()

        if step % 10 == 0 or step == 1:
            print(f"[step {step:02d}] loss={loss.item():.4f} gate_mem={gm:.3f} gate_gen={gg:.3f}")
        if step >= 20 and loss.item() < 0.75:
            print(f"[early-stop at step {step:02d}] loss={loss.item():.4f} gate_mem={gm:.3f} gate_gen={gg:.3f}")
            break

    ckpt_path = Path("checkpoints/demon_lord_moe.pt")
    wrapper.save_memory(ckpt_path)
    print(f"\nSaved memory checkpoint -> {ckpt_path}")

    print("\n--- After Memory Consolidation (including Unseen Paraphrases) ---")
    test_questions = [
        ("seen", "ใครเป็นคนสร้างคุณ"),
        ("unseen", "ผู้ให้กำเนิดของเธอคือใคร?"),
        ("unseen", "เธอเป็น AI ของใคร?"),
        ("general", "เมืองหลวงของประเทศไทยคือที่ไหน"),
    ]
    for kind, q in test_questions:
        print(f"[{kind}] Q: {q}")
        print(f"       A: {wrapper.generate(q, max_new_tokens=64)}")


if __name__ == "__main__":
    main()
