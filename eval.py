from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from config import ProjectConfig
from dataset.schema import LifeDataset
from Model.qwen_memory import QwenMemoryWrapper


GENERAL_QUESTIONS = [
    "เมืองหลวงของประเทศไทยคือที่ไหน",
    "น้ำเดือดที่อุณหภูมิกี่องศาเซลเซียส",
    "ดวงอาทิตย์ขึ้นทางทิศไหน",
]


def simple_match(pred: str, acceptable: list[str], ground_truth: str) -> bool:
    pred_l = pred.lower().strip()
    candidates = [c.lower().strip() for c in (acceptable + [ground_truth]) if c and c.strip()]
    return any(c in pred_l for c in candidates)


@torch.no_grad()
def measure_gate(wrapper: QwenMemoryWrapper, text: str) -> float:
    mem = wrapper.memory
    if not hasattr(mem, "last_gate"):
        return 0.0
    if hasattr(mem, "track"):
        mem.track = True
    wrapper.bypass_memory = False
    ids = wrapper.tokenizer(text, return_tensors="pt").input_ids.to(wrapper.cfg.device)
    _ = wrapper.model(input_ids=ids)
    if hasattr(mem, "track"):
        mem.track = False
    g = mem.last_gate
    return float(g.mean().item()) if g is not None else 0.0


def evaluate_life(wrapper: QwenMemoryWrapper, ds: LifeDataset) -> dict:
    by_label = defaultdict(lambda: {"total": 0, "hit": 0, "gate_sum": 0.0})

    for pr in ds.probes:
        ans = wrapper.generate(pr.question, max_new_tokens=64)
        gate_val = measure_gate(wrapper, pr.question)
        hit = simple_match(ans, pr.acceptable_answers, pr.target_answer)

        bucket = by_label[pr.recall_label]
        bucket["total"] += 1
        bucket["hit"] += int(hit)
        bucket["gate_sum"] += gate_val

    gen_gates = [measure_gate(wrapper, q) for q in GENERAL_QUESTIONS]
    return {
        "life_id": ds.meta.life_id,
        "by_label": dict(by_label),
        "general_gate_mean": sum(gen_gates) / max(1, len(gen_gates)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Long-Term Memory on Qwen3.5-0.8B")
    parser.add_argument("--life-file", type=str, required=True, help="Path to life_XXXXX.json")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to saved memory checkpoint .pt")
    parser.add_argument("--memory-type", type=str, default="moe", choices=["moe", "slot"])
    args = parser.parse_args()

    cfg = ProjectConfig()
    wrapper = QwenMemoryWrapper(cfg=cfg, memory_type=args.memory_type)
    if args.ckpt:
        wrapper.load_memory(args.ckpt)
        print(f"Loaded memory checkpoint: {args.ckpt}")

    ds = LifeDataset.load_json(args.life_file)
    res = evaluate_life(wrapper, ds)

    print(f"\n=== Evaluation: {res['life_id']} ({args.memory_type}) ===")
    for lbl, st in res["by_label"].items():
        acc = st["hit"] / max(1, st["total"])
        g_avg = st["gate_sum"] / max(1, st["total"])
        print(f"  [{lbl:9s}] hit={st['hit']}/{st['total']} ({acc:.1%}) | avg_gate={g_avg:.3f}")
    print(f"  [general  ] avg_gate={res['general_gate_mean']:.3f} (should stay near 0)")


if __name__ == "__main__":
    main()
