from __future__ import annotations

import argparse
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from config import ProjectConfig
from dataset.schema import LifeDataset
from Model.life_memory_moe import LifeMemoryMoE
from Model.qwen_memory import QwenMemoryWrapper


GENERAL_TEXTS_TH = [
    "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย",
    "น้ำเดือดที่อุณหภูมิ 100 องศาเซลเซียสที่ความดันบรรยากาศปกติ",
    "การออกกำลังกายสม่ำเสมอช่วยให้ระบบไหลเวียนโลหิตทำงานได้ดีขึ้น",
    "ดวงอาทิตย์ขึ้นทางทิศตะวันออกและตกทางทิศตะวันตก",
    "ภาษาไพทอนเป็นภาษาโปรแกรมที่นิยมใช้ในงานด้านปัญญาประดิษฐ์",
]


def encode_qa(tokenizer, question: str, answer: str, device: str, max_len: int = 256):
    from sys_prompt import with_sys
    messages = with_sys([{"role": "user", "content": question}], question)
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
    else:
        prompt = f"User: {question}\nAssistant: "

    eos = "<|im_end|>" if "<|im_end|>" in tokenizer.get_vocab() else (tokenizer.eos_token or "")
    p_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    full_ids = tokenizer(prompt + answer + eos, add_special_tokens=False).input_ids
    full_ids = full_ids[:max_len]
    prompt_len = min(len(p_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]

    input_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
    label_tensor = torch.tensor([labels], dtype=torch.long, device=device)
    return input_tensor, label_tensor


def compute_sleep_step_loss(
    wrapper: QwenMemoryWrapper,
    mem_input: torch.Tensor,
    mem_labels: torch.Tensor,
    gen_input: torch.Tensor,
    lam_kl: float,
    lam_gate: float,
) -> tuple[torch.Tensor, float, float]:
    mem = wrapper.memory

    # 1) Memory batch (gate_read should open sparsely; gate_write MUST close -> 0.0 on questions)
    wrapper.bypass_memory = False
    if hasattr(mem, "track"):
        mem.track = True
    out_m = wrapper.model(input_ids=mem_input, labels=mem_labels)
    g_m = getattr(mem, "last_gate", None)
    g_w_m = getattr(mem, "last_write_gate", None)

    # 2) General batch (gate_read and gate_write should both stay closed -> 0.0, logits match base)
    out_g = wrapper.model(input_ids=gen_input).logits
    g_g = getattr(mem, "last_gate", None)
    g_w_g = getattr(mem, "last_write_gate", None)
    if hasattr(mem, "track"):
        mem.track = False

    # Reference = ORIGINAL Qwen: memory bypassed AND LoRA (phase 2, train_nested.py) switched off
    import sys as _sys
    _tn = _sys.modules.get("train_nested")
    with torch.no_grad():
        wrapper.bypass_memory = True
        if _tn is not None:
            _tn.LoRALinear.enabled = False
        try:
            ref_logits = wrapper.model(input_ids=gen_input).logits
        finally:
            if _tn is not None:
                _tn.LoRALinear.enabled = True
            wrapper.bypass_memory = False

    kl = F.kl_div(
        F.log_softmax(out_g, dim=-1),
        F.log_softmax(ref_logits, dim=-1),
        log_target=True,
        reduction="batchmean",
    )

    gate_loss = torch.tensor(0.0, device=mem_input.device)
    g_m_mean, g_g_mean = 0.0, 0.0
    if g_m is not None and g_g is not None:
        # Selective Sparse Routing for Read Gate:
        # 1) General knowledge tokens must keep gate_read closed (0.0)
        close_gen = F.binary_cross_entropy(g_g, torch.zeros_like(g_g))
        # 2) Memory tokens: encourage peak activation on key entity tokens while keeping mean sparse (~0.25)
        peak_open = (0.85 - g_m.max()).clamp(min=0.0)
        sparse_reg = (g_m.mean() - 0.25).abs()
        gate_loss = close_gen + peak_open + 0.5 * sparse_reg
        g_m_mean = float(g_m.mean().item())
        g_g_mean = float(g_g.mean().item())

    if g_w_m is not None and g_w_g is not None:
        # Pure Neural Write Gate Control:
        # Both memory questions (g_w_m) and general questions (g_w_g) must close gate_write -> 0.0!
        w_close_mem = F.binary_cross_entropy(g_w_m, torch.zeros_like(g_w_m))
        w_close_gen = F.binary_cross_entropy(g_w_g, torch.zeros_like(g_w_g))
        gate_loss = gate_loss + 1.5 * w_close_mem + 1.0 * w_close_gen

    total = out_m.loss + lam_kl * kl + lam_gate * gate_loss
    return total, g_m_mean, g_g_mean


def train_on_life(
    wrapper: QwenMemoryWrapper,
    ds: LifeDataset,
    cfg: ProjectConfig,
    epochs_per_session: int = 2,
) -> None:
    mem = wrapper.memory
    tok = wrapper.tokenizer

    if isinstance(mem, LifeMemoryMoE):
        mem.open_new_period(today=0)
        params = mem.trainable_params()
    else:
        params = [p for p in mem.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.01)

    prev_day = 0
    for sess in ds.sessions:
        gap_days = max(0, sess.day - prev_day)
        if gap_days > 0:
            mem.forget(days=float(gap_days), rate=cfg.decay_per_day)
        prev_day = sess.day

        if isinstance(mem, LifeMemoryMoE) and sess.sleep_after:
            mem.open_new_period(today=sess.day)
            optimizer = torch.optim.AdamW(mem.trainable_params(), lr=cfg.lr, weight_decay=0.01)

        # Build QA pairs from session turns
        pairs: list[tuple[str, str]] = []
        for i in range(0, len(sess.turns) - 1, 2):
            q = sess.turns[i].text
            a = sess.turns[i + 1].text
            pairs.append((q, a))
        if not pairs:
            continue

        wrapper.model.train()
        for _ in range(epochs_per_session):
            random.shuffle(pairs)
            for q, a in pairs:
                mem_in, mem_lbl = encode_qa(tok, q, a, cfg.device)
                gen_text = random.choice(GENERAL_TEXTS_TH)
                gen_in = tok(gen_text, return_tensors="pt").input_ids.to(cfg.device)

                loss, gm, gg = compute_sleep_step_loss(
                    wrapper, mem_in, mem_lbl, gen_in, cfg.lam_kl, cfg.lam_gate
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()

        print(
            f"[{ds.meta.life_id}] session={sess.session_id} day={sess.day} "
            f"loss={loss.item():.4f} gate_mem={gm:.3f} gate_gen={gg:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Long-Term Memory on Qwen3.5-0.8B")
    parser.add_argument("--data-dir", type=str, default="dataset/generated")
    parser.add_argument("--memory-type", type=str, default="moe", choices=["moe", "slot"])
    parser.add_argument("--max-files", type=int, default=1, help="Number of life files to train on")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    cfg = ProjectConfig()
    print(f"Loading {cfg.base_model} on {cfg.device} (memory={args.memory_type})...")
    wrapper = QwenMemoryWrapper(cfg=cfg, memory_type=args.memory_type)

    files = sorted(Path(args.data_dir).glob("life_*.json"))[: args.max_files]
    if not files:
        raise SystemExit(f"No life_*.json files found in {args.data_dir}")

    for fp in files:
        ds = LifeDataset.load_json(fp)
        if ds.meta.split != "train":
            continue
        train_on_life(wrapper, ds, cfg, epochs_per_session=args.epochs)
        save_path = Path(args.save_dir) / f"{ds.meta.life_id}_{args.memory_type}.pt"
        wrapper.save_memory(save_path)
        print(f"Saved memory weights -> {save_path}")

        # Quick probe check
        if ds.probes:
            pr = ds.probes[0]
            ans = wrapper.generate(pr.question, max_new_tokens=64)
            print(f"Probe ({pr.recall_label}): Q={pr.question}\n  Target={pr.target_answer}\n  Model={ans}")


if __name__ == "__main__":
    main()
