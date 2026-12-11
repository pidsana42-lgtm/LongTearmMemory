"""
Outer-loop training of the NestedMemoryLayer inside Qwen (backend-agnostic: Modal or Colab).

Phase 1 (frozen):  Qwen frozen, only the memory layer (Loop 3 skills) is trained.
Phase 2 (LoRA)  :  optional. LoRA on the MLPs of the layers AFTER the memory layer, so the LLM learns to
                   USE what the memory returns. KL to the ORIGINAL Qwen (LoRA off, memory bypassed) keeps
                   general knowledge. At the end LoRA is merged into the weights -> still ONE plain model file.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import re
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ProjectConfig
from dataset.schema import LifeDataset
from Model.nested_memory import NestedMemoryLayer
from Model.qwen_memory import QwenMemoryWrapper
from train import GENERAL_TEXTS_TH, compute_sleep_step_loss, encode_qa

# Memory-layer variants compared in the same training/eval protocol
VARIANTS: dict[str, dict] = {
    "base": {},  # Titans-style: per-token delta rule + momentum, linear M (256), inner_steps=4
    "atlas": {   # Atlas: polynomial feature map + Omega rule (window) + Muon (Newton-Schulz)
        "mem_poly_dim": 24,
        "mem_omega_window": 16,
        "mem_muon": True,
        "mem_inner_steps": 1,
    },
    "wide": {    # same as base, linear memory widened 256 -> 512 (4x capacity of M)
        "mem_d_mem": 512,
    },
    # v3 (train_v3.py): shifted keys + residual-relative injection, curriculum with random entities
    "v3": {"mem_shift_key": True, "mem_res_rel": True},
    "v3_atlas": {"mem_shift_key": True, "mem_res_rel": True, "mem_poly_dim": 24, "mem_omega_window": 16,
                 "mem_muon": True, "mem_inner_steps": 1},
    # v4 wide: same as v3_atlas with the fast associative memory widened 256 -> 512 (2x rows, ~1.7x cells)
    "v3_atlas_wide": {"mem_shift_key": True, "mem_res_rel": True, "mem_poly_dim": 24, "mem_omega_window": 16,
                      "mem_muon": True, "mem_inner_steps": 1, "mem_d_mem": 512},
}
# v4 = same architectures as v3_atlas / v3_atlas_wide, trained by train_v4.py
VARIANTS["v4_atlas"] = VARIANTS["v3_atlas"]
VARIANTS["v4_atlas_wide"] = VARIANTS["v3_atlas_wide"]
VARIANTS["v4_atlas_wideb"] = VARIANTS["v3_atlas_wide"]
# v5: memory at several depths (primary at layer 18 + extra layers), warm-started from v4_atlas
VARIANTS["v5_l10"] = {**VARIANTS["v3_atlas"], "mem_extra_layers": (10,)}
VARIANTS["v5_l6_12"] = {**VARIANTS["v3_atlas"], "mem_extra_layers": (6, 12)}
# phase B runs (same architectures, different training recipes)
for _n in ("v4_atlas_wide_r41", "v4_atlas_wide_lora", "v4_atlas_wide_rec41"):
    VARIANTS[_n] = VARIANTS["v3_atlas_wide"]
VARIANTS["v5_l10_r42"] = VARIANTS["v5_l10"]
VARIANTS["v5_l6_12_r42"] = VARIANTS["v5_l6_12"]
VARIANTS["v5_l10_rl_a"] = VARIANTS["v5_l10"]
VARIANTS["v5_l10_rl_b"] = VARIANTS["v5_l10"]
VARIANTS["v5_l10_rl_c"] = VARIANTS["v5_l10"]
VARIANTS["v5_l10_rl_d"] = VARIANTS["v5_l10"]
# v5b: same architecture as v5, + real-word personal facts (TH+EN) in training (personal_facts.py)
VARIANTS["v5b"] = VARIANTS["v5_l10"]
VARIANTS["v5c"] = VARIANTS["v5_l10"]   # v5b + secretary/agent memory (assistant_facts.py)
VARIANTS["v5c_think"] = {**VARIANTS["v5_l10"], "think_recall": True}
VARIANTS["v5d"] = {**VARIANTS["v5_l10"], "think_recall": True}   # + multi-turn memory/knowledge fusion data   # + recall note inside <think> before answering
VARIANTS["v5e"] = VARIANTS["v5_l10"]   # v5b + multi-fact capacity curriculum (multifact.py), no think
VARIANTS["v6f"] = {**VARIANTS["v5_l10"], "mem_fact_write": True}   # v6: fact-level writes (one association per fact)
VARIANTS["v7"] = {**VARIANTS["v5_l10"], "mem_fact_write": True, "mem_loops": 3}   # v7: fact writes into a deep looped memory (1 block x 3 rounds)
VARIANTS["v6g2"] = {**VARIANTS["v5_l10"], "mem_fact_write": True, "mem_update_rule": "gdn2"}   # fact writes + Gated DeltaNet-2 erase/write rule
VARIANTS["v6f2"] = VARIANTS["v6f"]   # v6f re-run after the init fix (open fact gate, v5b-equivalent pooling, Omega window); v6f-wip keeps the failed run
VARIANTS["v5e_mh"] = {**VARIANTS["v5_l10"], "mem_heads": 4}   # v9 test: v5e architecture with 4-head M
VARIANTS["v7_mh"] = {**VARIANTS["v7"], "mem_heads": 4}       # v7 + 4-head M
VARIANTS["v6g2_mh"] = {**VARIANTS["v6g2"], "mem_heads": 4}
VARIANTS["v6f2_mh"] = {**VARIANTS["v6f2"], "mem_heads": 4}
# v9big (user 2026-11-30): bigger fast memory M + three memory depths. d_mem 256 -> 512: M per layer 256x832 -> 512x1088
# (2.6x cells); layers 10+18 -> 12+18+22 (3 x 557k cells = 7.9x total). d_mem 768 ran out of memory on a 24 GB L4
# (backward, CUBLAS_STATUS_ALLOC_FAILED). Init: tools/make_v9big_init.py (from v8).
VARIANTS["v9big"] = {**VARIANTS["v5_l10"], "mem_d_mem": 512, "mem_extra_layers": (12, 22)}
# v10x (user 2026-11-30, "X-shape"): hourglass memory -- narrow M (d_mem 128) but DEEP: 4 untied fast residual blocks
# [M1 | B1..B4] (128 x 1216 per layer, < v5e 256 x 832), at 4 depths 6+12+18+22. Init: tools/make_x_init.py from v8.
VARIANTS["v10x"] = {**VARIANTS["v5_l10"], "mem_d_mem": 128, "mem_loops": 4, "mem_untied": True, "mem_extra_layers": (6, 12, 22)}
# v11: v9big with the early memory moved 12 -> 14, where Thai/English directions align best (agy emotion probe 2026-11-30:
# EN-TH cosine L12 .70, L14 .77 peak, L18 .64, L22 .51). Only change vs v9big -> isolates the cross-language effect.
VARIANTS["v11"] = {**VARIANTS["v5_l10"], "mem_d_mem": 512, "mem_extra_layers": (14, 22)}
# v11c (2026-12-01): v9big + causal running-mean key/query centering (xling probes: language offset dominates keys;
# centering + context restores cross-language matching on raw hidden states 22% -> 58%). Layers unchanged (12+18+22).
VARIANTS["v11c"] = {**VARIANTS["v9big"], "mem_key_center": True, "mem_key_center_mode": "base"}
# v11x (2026-12-01): v9big architecture unchanged; data = v8 multifact (forms/retell) + cross-script bilingual facts
# (launched with dataset/multifact_train_v11x2.jsonl = v9big's multifact_train 978 + 800 xscript). Token probe: L18 M already retrieves the right fact across languages ~45% but
# answers in the WRITTEN language -> teach answering in the question language.
VARIANTS["v11x"] = dict(VARIANTS["v9big"])
# v11k (2026-12-01): v9big + fact-level writes (key = learned causal pool of the context BEFORE the value, value = span
# ending at t). Capacity probe: 8-fact errors are flat over position (interference) and shift_key write keys are generic
# function tokens (" a", " the", " is", "เป็น") -> facts collide in M. heads=1, so the fact_write+heads NaN bug does not apply.
VARIANTS["v11k"] = {**VARIANTS["v9big"], "mem_fact_write": True}
# v12 (2026-12-01): v11k architecture (fact-level writes) + v11x2 cross-script data; launch only if both help.
VARIANTS["v12"] = dict(VARIANTS["v11k"])
# v13 (2026-12-01): v9big architecture + LoRA on the frozen Qwen (rank/start via LORA_RANK / LORA_START env in the job).
# v13a: LoRA on layers 19-23 (after the main memory: learn to USE / translate what M returns).
# v13b: LoRA from layer 6 (also shapes the hidden states the memories write keys from: capacity / interference).
VARIANTS["v13a"] = dict(VARIANTS["v9big"])
VARIANTS["v13b"] = dict(VARIANTS["v9big"])
# v14 (2026-12-01): v13a (LoRA 19-23) + context-teacher distillation (CTX_KD env, train_v4._ctx_teacher).
VARIANTS["v14"] = dict(VARIANTS["v9big"])
# v15 (2026-12-01): v14 + on-policy KL (CTX_ONPOLICY) + never-told refusal distillation (CTX_NEVER, CTX_INSTR).
VARIANTS["v15"] = dict(VARIANTS["v9big"])
# v15b (2026-12-01): v13a + CONTRASTIVE hidden-state distillation (CTX_HID_MODE=contrast, hidden idx 20,21, value position).
VARIANTS["v15b"] = dict(VARIANTS["v9big"])
VARIANTS["v16"] = dict(VARIANTS["v9big"])   # v13b LoRA L6-23 + contrastive hidden distillation + canned never-told refusal SFT (from v13b s400)
VARIANTS["v13c"] = dict(VARIANTS["v9big"])  # v13b continued 400 more steps (control for v16)
VARIANTS["v17"] = dict(VARIANTS["v9big"])   # v13c s200 + interference distillation (CTX_ISO): multi-fact read must match the fact-alone read
VARIANTS["v18"] = dict(VARIANTS["v9big"])   # v13c s200 + key-alignment InfoNCE at L18 (CTX_KALIGN): answer query must pick the key that preceded the value
VARIANTS["v20c"] = dict(VARIANTS["v9big"])  # v18 + Gemini-Carbon abstain read (MEM_ABSTAIN=carbon: G_fam ridge familiarity, p_found, [ABSENT]) + sparse write gate + hard-negative never-told
VARIANTS["v20m"] = dict(VARIANTS["v9big"])  # v18 + Claude abstain read (MEM_ABSTAIN=gate: pre-norm read strength feeds gate_read) + same training
VARIANTS["v20c2"] = dict(VARIANTS["v9big"])  # v20c + Gemini r2 bug fixes (L18-only abstain, PF positions, G_fam theta/decay, conf_x dropout)
VARIANTS["v20m2"] = dict(VARIANTS["v9big"])  # v20m + same fixes
VARIANTS["v19c"] = dict(VARIANTS["v9big"])   # v18 + semantic write (Gemini Carbon: attention-pooled deep topic key + forward span value + ridge/RLS memory)
VARIANTS["v19m"] = dict(VARIANTS["v9big"])   # v18 + semantic write (Claude: deep state of t-1 as key + forward span value, Muon kept)
VARIANTS["v21a"] = dict(VARIANTS["v9big"])   # v19c + fixed abstain (CONF_LR/BIAS/FEAT bounded, NEVER_W, no near-miss)
VARIANTS["v21b"] = dict(VARIANTS["v9big"])   # v21a + NEARMISS_P .5 ("you never told me X, but you told me Y")
VARIANTS["v22a"] = dict(VARIANTS["v9big"])
VARIANTS["v22b"] = dict(VARIANTS["v9big"])
VARIANTS["v23a"] = dict(VARIANTS["v9big"])
VARIANTS["v23b"] = dict(VARIANTS["v9big"])
VARIANTS["v23s"] = dict(VARIANTS["v9big"])
VARIANTS["v24j"] = dict(VARIANTS["v9big"])
VARIANTS["v24"] = dict(VARIANTS["v9big"])
VARIANTS["v25b"] = dict(VARIANTS["v9big"])
VARIANTS["v25p"] = dict(VARIANTS["v9big"])
VARIANTS["v25q"] = dict(VARIANTS["v9big"])
VARIANTS["v26a"] = dict(VARIANTS["v9big"])
VARIANTS["v26b"] = dict(VARIANTS["v9big"])
VARIANTS["v27"] = dict(VARIANTS["v9big"])
VARIANTS["v28a"] = dict(VARIANTS["v9big"])
VARIANTS["v28b"] = dict(VARIANTS["v9big"])
VARIANTS["v29a"] = dict(VARIANTS["v9big"])
VARIANTS["v30a"] = dict(VARIANTS["v9big"])
VARIANTS["v30b"] = dict(VARIANTS["v9big"])
VARIANTS["v30c"] = dict(VARIANTS["v9big"])
VARIANTS["v30d"] = dict(VARIANTS["v9big"])
VARIANTS["v30e"] = dict(VARIANTS["v9big"])
VARIANTS["v30f"] = dict(VARIANTS["v9big"])
VARIANTS["v30g"] = dict(VARIANTS["v9big"])
VARIANTS["v31b"] = dict(VARIANTS["v9big"])
VARIANTS["v32a"] = dict(VARIANTS["v9big"])
VARIANTS["v2a"] = dict(VARIANTS["v9big"])
VARIANTS["v2b"] = {**VARIANTS["v9big"], "mem_extra_layers": (12,)}
VARIANTS["smk30b"] = dict(VARIANTS["v9big"])
VARIANTS["smk30d"] = dict(VARIANTS["v9big"])
VARIANTS["v25a"] = dict(VARIANTS["v9big"])
VARIANTS["v24s"] = dict(VARIANTS["v9big"])
VARIANTS["v24c"] = dict(VARIANTS["v9big"])
VARIANTS["v24b"] = dict(VARIANTS["v9big"])
# v6: same recipe on the bigger Qwen3.5-2B (24 layers, hidden 2048) -> memory again at layers 10 + 18
VARIANTS["v6_2b_s1"] = {**VARIANTS["v3_atlas"], "base_model": "Qwen/Qwen3.5-2B"}   # stage 1 (train_v3 curriculum)
VARIANTS["v6_2b"] = {**VARIANTS["v5_l10"], "base_model": "Qwen/Qwen3.5-2B"}
# long continuation runs of v6_2b (same architecture)
for _n in ("v6b_2b", "v6c_2b", "v6d_2b", "v6e_2b"):
    VARIANTS[_n] = VARIANTS["v6_2b"]

OCCUPATIONS_TH = [
    "ครู", "พยาบาล", "หมอ", "ทันตแพทย์", "เภสัชกร", "วิศวกรโยธา", "วิศวกรไฟฟ้า", "สถาปนิก",
    "นักบัญชี", "ทนายความ", "ตำรวจ", "ทหาร", "นักบิน", "แอร์โฮสเตส", "พ่อครัว", "บาริสต้า",
    "ชาวนา", "ชาวประมง", "ช่างไม้", "ช่างยนต์", "ช่างตัดผม", "นักร้อง", "นักแสดง", "นักเขียน",
    "นักข่าว", "ยูทูบเบอร์", "นักกีฬา", "โค้ชฟิตเนส", "นักวิทยาศาสตร์", "นักวิจัย", "พนักงานธนาคาร",
    "พนักงานขาย", "แม่ค้าออนไลน์", "คนขับรถแท็กซี่", "ไรเดอร์ส่งอาหาร", "สัตวแพทย์", "นักจิตวิทยา",
    "นักการตลาด", "นักวิเคราะห์ข้อมูล", "โปรแกรมเมอร์", "ช่างภาพอิสระ", "นักออกแบบกราฟิก",
]


def variant_options(variant: str) -> dict:
    """'base_lora' -> options of 'base' (LoRA is merged into weights, architecture unchanged)."""
    return VARIANTS[variant.removesuffix("_lora")]


def ckpt_name(variant: str) -> str:
    if variant.startswith(("v3", "v4", "v5", "v6")):
        return f"unified_nested_L18_{variant}_blank.pt"
    if variant == "base":
        return "unified_nested_L18_v2_blank.pt"
    return f"unified_nested_L18_v2_{variant}_blank.pt"


# ---------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    enabled: bool = True  # class-wide switch: off = exact original Qwen (used for the KL reference)

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device) * (1.0 / rank))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not LoRALinear.enabled:
            return y
        return y + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(y.dtype)

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        w = self.base.weight
        w.add_((self.B @ self.A * self.scale).to(w.dtype))
        return self.base


def add_lora(wrapper: QwenMemoryWrapper, rank: int) -> list[LoRALinear]:
    mods = []
    layers = wrapper.model.model.layers
    for i in range(wrapper.hook_layer_idx + 1, len(layers)):
        mlp = layers[i].mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(mlp, name, None)
            if isinstance(lin, nn.Linear):
                lm = LoRALinear(lin, rank=rank)
                setattr(mlp, name, lm)
                mods.append(lm)
    return mods


def merge_lora(wrapper: QwenMemoryWrapper) -> None:
    for layer in wrapper.model.model.layers:
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            lm = getattr(mlp, name, None)
            if isinstance(lm, LoRALinear):
                setattr(mlp, name, lm.merged())


# ---------------------------------------------------------------------------- one training step (one life)
def _chat(tok, text: str) -> str:
    try:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return text


def life_step(w: QwenMemoryWrapper, ds: LifeDataset, device: str) -> tuple[torch.Tensor, float, float]:
    mem = w.memory
    tok = w.tokenizer
    mem.reset_memory()

    # Pick the probe FIRST so the turns that actually contain its answer get written into memory.
    active = [p for p in ds.probes if p.recall_label != "forgotten" or p.q_type == "absent"] or ds.probes
    pr = random.choice(active)
    targets = set(pr.target_events)
    past = [s for s in ds.sessions if s.day <= pr.day] or ds.sessions
    evidence = [t.text for s in past for t in s.turns if t.speaker == "self" and targets & set(t.refs)]
    if not evidence:
        evidence = [t.text for s in past for t in s.turns if targets & set(t.refs)]
    if not evidence:
        evidence = [e.summary for e in ds.timeline if e.event_id in targets]
    distractors = [t.text for s in past for t in s.turns
                   if t.speaker == "self" and not (targets & set(t.refs))
                   and "?" not in t.text and "ไหม" not in t.text and "อะไร" not in t.text]
    random.shuffle(distractors)

    mem.keep_grad_state = True
    mem.online_update = True
    write_open = []
    p_name = ds.persona.name
    p_occ = random.choice(OCCUPATIONS_TH + [ds.persona.occupation])
    msgs = [f"สวัสดีครับ จำไว้ให้ดีนะ ผมชื่อ{p_name} มีอาชีพเป็น{p_occ}"]
    evidence.sort(key=lambda s: 0 if re.search(r"วันที่ \d+", s) else 1)  # dated fact turns first
    msgs += evidence[:3] + distractors[:2]
    random.shuffle(msgs)
    for raw in msgs:
        ctx = _chat(tok, raw)
        enc = tok(ctx, return_tensors="pt", add_special_tokens=False, truncation=True,
                  max_length=140, return_offsets_mapping=True)
        c0 = ctx.find(raw)
        c1 = c0 + len(raw)
        content = [1.0 if (c0 >= 0 and a < c1 and b > c0) else 0.0 for a, b in enc.offset_mapping[0].tolist()]
        w.model(input_ids=enc.input_ids.to(device))
        if mem.last_write_gate is not None:
            gw = mem.last_write_gate  # open on the user's words, closed on chat-template tags
            tgt = torch.tensor(content, device=gw.device, dtype=gw.dtype).view(1, -1, 1)
            write_open.append(F.binary_cross_entropy(gw, tgt))

    name_q, name_a = random.choice([
        ("ผมชื่ออะไรครับ และทำอาชีพอะไร", f"คุณชื่อ{p_name}ครับ และมีอาชีพเป็น{p_occ}"),
        ("ผมชื่ออะไรครับ", f"คุณชื่อ{p_name}ครับ และทำงานเป็น{p_occ}"),
        ("คุณจำได้ไหมว่าฉันชื่ออะไร", f"จำได้ครับ คุณชื่อ{p_name}ครับ"),
        ("ฉันชื่ออะไรและทำอาชีพอะไร", f"คุณชื่อ{p_name} และมีอาชีพเป็น{p_occ}ครับ"),
    ])
    qa = [(name_q, name_a), (pr.question, pr.target_answer)]

    # End of chat: consolidate M -> slots, then time passes (M fades, slots persist)
    mem.consolidate()
    days_gap = random.choice([0, 1, 3, 7, 14, 30, 60])
    M_c, S_c, V_c, bx_c, bs_c = mem._grad_state
    saved = (M_c * math.exp(-0.05 * days_gap), S_c * 0.0 if days_gap else S_c, V_c, bx_c, bs_c)

    loss_sum = torch.tensor(0.0, device=device)
    gm = gg = 0.0
    for i, (q, a) in enumerate(qa):
        mem._grad_state = tuple(t.clone() for t in saved)
        mem_in, mem_lbl = encode_qa(tok, q, a, device)
        gen_q = random.choice(["เมืองหลวงของประเทศไทยคือที่ไหน", "น้ำเดือดที่อุณหภูมิกี่องศาเซลเซียส",
                               "ดวงอาทิตย์ขึ้นทางทิศใด", "ภาษาไพทอนนิยมใช้ในงานด้านใด"] + GENERAL_TEXTS_TH)
        gen_in = tok(_chat(tok, gen_q), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        loss, gm, gg = compute_sleep_step_loss(w, mem_in, mem_lbl, gen_in, lam_kl=0.5, lam_gate=0.8)
        loss_sum = loss_sum + (2.5 if i == 0 else 1.0) * loss
    total = loss_sum / 3.5
    if write_open:
        total = total + 0.8 * (sum(write_open) / len(write_open))
    return total, gm, gg


# ---------------------------------------------------------------------------- main entry
def train(
    variant: str,
    data_dir: str | Path,
    ckpt_dir: str | Path,
    epochs: int = 6,
    fresh: bool = True,
    max_lives: int = 0,
    lora_epochs: int = 0,
    lora_rank: int = 16,
    commit: Callable[[], None] = lambda: None,
) -> dict:
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = ProjectConfig(dtype=torch.bfloat16, **variant_options(variant))
    print(f"Variant={variant} options={variant_options(variant)} epochs={epochs} lora_epochs={lora_epochs}", flush=True)
    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
    mem = w.memory
    assert isinstance(mem, NestedMemoryLayer)

    ck1 = ckpt_dir / ckpt_name(variant)
    if fresh:
        print("Fresh start: memory layer randomly initialised", flush=True)
    elif ck1.exists():
        w.model.load_state_dict(torch.load(ck1, map_location=cfg.device), strict=False)
        print(f"Resumed from {ck1}", flush=True)

    files = sorted(Path(data_dir).glob("life_*.json"))
    train_files = [f for f in files if LifeDataset.load_json(f).meta.split == "train"]
    if max_lives:
        train_files = train_files[:max_lives]
    log: dict = {"phase1": [], "phase2": []}

    def run_phase(name: str, n_epochs: int, params: list, lr_groups: list[dict], ck: Path) -> None:
        opt = torch.optim.AdamW(lr_groups, weight_decay=0.01)
        w.model.train()
        for epoch in range(1, n_epochs + 1):
            random.shuffle(train_files)
            tot, steps = 0.0, 0
            gm = gg = 0.0
            for fp in train_files:
                ds = LifeDataset.load_json(fp)
                if not ds.sessions or not ds.probes:
                    continue
                loss, gm, gg = life_step(w, ds, cfg.device)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                mem._grad_state = None
                tot += loss.item()
                steps += 1
                if steps % 35 == 0 or max_lives:
                    print(f"  [{name} epoch {epoch:02d} step {steps:03d}/{len(train_files)}] "
                          f"avg_loss={tot/steps:.4f} gate_mem={gm:.3f} gate_gen={gg:.3f}", flush=True)
            avg = tot / max(1, steps)
            log[name].append({"epoch": epoch, "avg_loss": round(avg, 4), "gate_mem": round(gm, 4), "gate_gen": round(gg, 4)})
            print(f"[{name} epoch {epoch:02d}/{n_epochs:02d}] avg_loss={avg:.4f} gate_mem={gm:.3f} gate_gen={gg:.3f}", flush=True)
            if name == "phase1":  # phase-2 checkpoints are written merged at the end
                mem.reset_memory()
                w.save_unified_model(ck)
                commit()

    # ---- Phase 1: Qwen frozen, memory layer only
    if epochs > 0:
        mem_params = [p for p in mem.parameters() if p.requires_grad]
        run_phase("phase1", epochs, mem_params, [{"params": mem_params, "lr": 1e-3}], ck1)

    # ---- Phase 2: unfreeze via LoRA on layers after the memory layer
    if lora_epochs > 0:
        lora_mods = add_lora(w, lora_rank)
        lora_params = [p for m in lora_mods for p in (m.A, m.B)]
        mem_params = [p for p in mem.parameters() if p.requires_grad]
        print(f"Phase 2: LoRA r={lora_rank} on {len(lora_mods)} MLP linears (layers {w.hook_layer_idx + 1}+)", flush=True)
        ck2 = ckpt_dir / ckpt_name(f"{variant}_lora")
        run_phase("phase2", lora_epochs, mem_params + lora_params,
                  [{"params": mem_params, "lr": 1e-4}, {"params": lora_params, "lr": 1e-4}], ck2)
        merge_lora(w)
        mem.reset_memory()
        w.save_unified_model(ck2)
        commit()
        print(f"Phase 2 merged -> {ck2}", flush=True)
    return log
