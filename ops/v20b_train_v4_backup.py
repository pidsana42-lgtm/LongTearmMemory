"""
v4: fine-tune v3 on public memory data + generic copying + multi-session interference.

Data (dataset/external/prepared, built by dataset/prepare_external.py):
  - iapp/iapp_wiki_qa_squad : Thai Wikipedia extractive QA. Passage chunks are TOLD, question asked later.
  - Muennighoff/babi        : 20 bAbI tasks (state tracking: objects move, facts get updated).
  - nayohan/multi_session_chat (MSC): chit-chat sessions used as INTERFERENCE between the fact and the question.
  - RULER-style generator   : random key -> random value (Latin / Thai chars / digits / codes, many templates,
                              updates), so the memory must copy ANY token string, not a known list.
  - v3 synthetic + life episodes (kept at a small share).
Multi-session: with p=0.5 an episode gets 1-3 extra sessions (MSC / other passages) between telling and asking,
each followed by consolidate() and a time gap -> trains long-horizon retention / consolidation into slots.
"""
from __future__ import annotations

import json
import os
import math
from pathlib import Path
import random
import string
import time
from typing import Callable

import torch

from config import ProjectConfig
from dataset.schema import LifeDataset
from Model.qwen_memory import QwenMemoryWrapper
from train_nested import variant_options
from train_v3 import FILLERS, NEVER_TOLD, life_episode, make_episode, qa_loss, write_messages

PREP = Path(__file__).resolve().parent / "dataset" / "external" / "prepared"


def _jsonl(name: str) -> list:
    p = PREP / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------------------- RULER-style generic copy
THAI_CONS = "กขคงจฉชซญดตถทธนบปผพฟภมยรลวศสหอฮ"
THAI_VOW = ["า", "ิ", "ี", "ุ", "ู", "ะ", "ำ", "เ", "แ", "โ", ""]
KEYS = ["รหัสตู้เก็บของ", "รหัสผ่าน Wi-Fi", "เลขห้องพัก", "รหัสพนักงาน", "เลขพัสดุ", "ชื่อ Wi-Fi", "รหัสลับ", "เลขที่บัญชี",
        "ป้ายทะเบียนรถ", "ชื่อเล่นใหม่", "ชื่อโปรเจกต์", "ชื่อหุ่นยนต์", "ชื่อร้าน", "ชื่อเรือ", "รหัสห้องเรียน", "ชื่อทีม"]


def rand_value(rng: random.Random) -> str:
    k = rng.random()
    if k < 0.25:   # unpronounceable Latin
        return "".join(rng.choice(string.ascii_letters) for _ in range(rng.randint(4, 9)))
    if k < 0.4:    # pronounceable Latin name
        syl = ["ka", "zo", "rim", "tex", "lu", "ven", "qua", "dor", "mi", "sha", "bel", "xan", "thi", "ppe", "or"]
        return "".join(rng.choice(syl) for _ in range(rng.randint(2, 3))).capitalize()
    if k < 0.6:    # random Thai characters
        return "".join(rng.choice(THAI_CONS) + rng.choice(THAI_VOW) for _ in range(rng.randint(2, 4)))
    if k < 0.8:    # digits
        return str(rng.randint(10, 99999999))
    return f"{''.join(rng.choice(string.ascii_uppercase) for _ in range(2))}-{rng.randint(100, 9999)}"


def copy_episode(rng: random.Random) -> dict:
    n = rng.randint(1, 5)
    keys = rng.sample(KEYS, n)
    vals = [rand_value(rng) for _ in keys]
    say = [
        lambda k, v: f"{k}ของผมคือ {v}", lambda k, v: f"จำไว้นะ {k} = {v}", lambda k, v: f"{v} คือ{k}ของผม",
        lambda k, v: f"ผมตั้ง{k}ว่า {v}", lambda k, v: f"ช่วยจด{k}ให้หน่อย: {v}", lambda k, v: f"My {k} is {v}",
        lambda k, v: f"{k} -> {v}", lambda k, v: f"เรื่อง{k}นะ ใช้ {v} ครับ",
    ]
    ask = [lambda k: f"{k}ของผมคืออะไร", lambda k: f"ผมบอก{k}ไว้ว่าอะไรนะ", lambda k: f"What is my {k}?",
           lambda k: f"{k}ที่ผมให้จดไว้คืออะไร"]
    msgs = [rng.choice(say)(k, v) for k, v in zip(keys, vals)]
    if rng.random() < 0.4 and n > 1:   # pack several facts into one message
        msgs = [" และ ".join(msgs)]
    qa = []
    order = list(range(n))
    rng.shuffle(order)
    for i in order[:2]:
        val = vals[i]
        if rng.random() < 0.25:        # update: later message overrides the value
            val = rand_value(rng)
            msgs.append(rng.choice([f"แก้ไขนะ {keys[i]}เปลี่ยนเป็น {val} แล้ว", f"อัปเดต: {keys[i]}ใหม่คือ {val}"]))
        qa.append((rng.choice(ask)(keys[i]), f"{keys[i]}ของคุณคือ {val} ครับ", val))
    if rng.random() < 0.15:
        k = rng.choice([x for x in KEYS if x not in keys])
        qa.append((rng.choice(ask)(k), NEVER_TOLD, None))
    return {"sessions": [{"msgs": msgs, "gap": 0}], "qa": qa}


# ---------------------------------------------------------------------------- public datasets
class Pools:
    def __init__(self, split: str):
        self.iapp = _jsonl(f"iapp_{'train' if split == 'train' else 'test'}.jsonl")
        self.babi = _jsonl(f"babi_{'train' if split == 'train' else 'test'}.jsonl")
        self.msc = _jsonl("msc_chitchat.jsonl")


def iapp_episode(P: Pools, rng: random.Random) -> dict:
    x = rng.choice(P.iapp)
    msgs = list(x["chunks"])
    if rng.random() < 0.5:   # same-session distractor passage
        y = rng.choice(P.iapp)
        msgs += y["chunks"][:2]
        rng.shuffle(msgs)
    return {"sessions": [{"msgs": msgs[:4], "gap": 0}], "qa": [(x["q"], x["a"], x["a"])]}


def babi_episode(P: Pools, rng: random.Random) -> dict:
    x = rng.choice(P.babi)
    lines = x["lines"]
    step = rng.choice([1, 2, 3, 4])
    msgs = [" ".join(lines[i:i + step]) for i in range(0, len(lines), step)][-8:]
    return {"sessions": [{"msgs": msgs, "gap": 0}], "qa": [(x["q"], x["a"], x["a"])]}


def interference_session(P: Pools, rng: random.Random) -> dict:
    r = rng.random()
    if r < 0.5:
        d = rng.choice(P.msc)
        i = rng.randrange(0, max(1, len(d) - 3))
        msgs = d[i:i + rng.randint(1, 3)]
    elif r < 0.8:
        msgs = rng.choice(P.iapp)["chunks"][:rng.randint(1, 2)]
    else:
        msgs = rng.sample(FILLERS, rng.randint(1, 3))
    return {"msgs": msgs, "gap": rng.choice([0, 1, 2, 3, 7, 14])}


def v3_wrap(ep: dict) -> dict:
    return {"sessions": [{"msgs": ep["msgs"], "gap": 0}], "qa": [(t[0], t[1], t[2]) for t in ep["qa"]],
            "final_gap": ep["gap"]}


FUSION: list = []   # v5d multi-turn memory+knowledge conversations (dataset/fusion_*), loaded by train_v4


def load_fusion(path: str) -> list:
    rows = []
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if r.get("memory_sessions") and r.get("turns"):
            rows.append(r)
    return rows


def sample_episode(P: Pools, lives: list, rng: random.Random, mix_personal: float = 0.0, V=None,
                   mix_assistant: float = 0.0, mix_fusion: float = 0.0, mix_multifact: float = 0.0,
                   mix_mnc: float = 0.0) -> dict:
    if mix_mnc > 0 and rng.random() < mix_mnc:   # v8: memory != context (aggregate / implicit / update)
        from multifact import MNC, mnc_episode
        if MNC:
            return mnc_episode(rng)
    if mix_multifact > 0 and rng.random() < mix_multifact:   # v5e: several facts per chat, every fact asked
        from multifact import MULTIFACT, multifact_episode
        if MULTIFACT:
            ep = multifact_episode(rng)
            if rng.random() < 0.3:
                ep["sessions"].append(interference_session(P, rng))
            ep.setdefault("final_gap", rng.choice([0, 0, 1, 3, 7]))
            return ep
    if FUSION and mix_fusion > 0 and rng.random() < mix_fusion:
        return {"fusion": rng.choice(FUSION), "gaps": [rng.choice([0, 1, 2, 3]) for _ in range(4)],
                "final_gap": rng.choice([0, 1, 3, 7])}
    r = rng.random()
    if V is not None and mix_assistant > 0 and rng.random() < mix_assistant:   # v5c: secretary / agent memory
        from assistant_facts import assistant_episode
        ep = assistant_episode(V, rng, "train")
    elif V is not None and rng.random() < mix_personal:   # v5b/v6: real-word personal facts (TH + EN)
        from personal_facts import personal_episode
        ep = personal_episode(V, rng)
    elif r < 0.30:
        ep = copy_episode(rng)
    elif r < 0.55:
        ep = iapp_episode(P, rng)
    elif r < 0.70:
        ep = babi_episode(P, rng)
    elif r < 0.85 or not lives:
        ep = v3_wrap(make_episode(rng.choice(["A", "B"]), rng))
    else:
        e = life_episode(rng.choice(lives), rng)
        ep = {"sessions": [{"msgs": e["msgs"], "gap": 0}], "qa": [(q, a, None) for q, a in e["qa"]], "final_gap": e["gap"]}
    if rng.random() < 0.5:   # long-horizon: interference sessions between telling and asking
        for _ in range(rng.randint(1, 3)):
            ep["sessions"].append(interference_session(P, rng))
    # cap total messages (backprop through every write)
    budget = 10
    for s in ep["sessions"]:
        s["msgs"] = s["msgs"][:max(1, budget)]
        budget -= len(s["msgs"])
    ep["sessions"] = [s for s in ep["sessions"] if s["msgs"]]
    ep.setdefault("final_gap", rng.choice([0, 0, 1, 3, 7]))
    return ep


# ---------------------------------------------------------------------------- dense recall loss (v4b)
LAM_FACT_SPARSE = float(os.environ.get("LAM_FACT_SPARSE", 0.1))   # v6 fact-gate sparsity weight
FACT_SPARSE_RAMP = {"f": 0.0}   # 0 for the first 30% of training (let writes work first), then ramps to 1


def write_messages_rec(w: QwenMemoryWrapper, msgs: list[str], dev: str, recs: list | None) -> list[torch.Tensor]:
    """Feed told messages; BCE on every memory layer's write gate (open on the user's words, closed on template);
    if recs is a list, remember (key-side x[t-1], next id[t]) per memory layer for the dense recall loss."""
    import torch.nn.functional as F
    from train_nested import _chat
    mems = getattr(w, "mems", [w.memory])
    tok = w.tokenizer
    w.memory.keep_grad_state = True
    w.memory.online_update = True
    out = []
    for raw in msgs:
        ctx = _chat(tok, raw)
        enc = tok(ctx, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=140,
                  return_offsets_mapping=True)
        c0 = ctx.find(raw)
        c1 = c0 + len(raw)
        content = [1.0 if (c0 >= 0 and a < c1 and b > c0) else 0.0 for a, b in enc.offset_mapping[0].tolist()]
        ids = enc.input_ids.to(dev)
        w.model(input_ids=ids)
        m = torch.tensor(content[1:], device=dev) > 0
        for li, mem in enumerate(mems):
            gw = mem.last_write_gate
            if getattr(mem, "fact_write", False) and mem.last_fact_gate is not None:
                # v6: no hand-made "open on every user word" target; only a sparsity cost on fact writes, so the
                # model learns by itself where a fact is complete (recall loss pulls writes, this pushes them down)
                out.append(LAM_FACT_SPARSE * FACT_SPARSE_RAMP["f"] * mem.last_fact_gate.mean())
            elif gw is not None and WGATE_SPARSE:
                cm = torch.tensor(content, device=gw.device, dtype=gw.dtype).view(1, -1, 1)
                tm = 1.0 - cm
                l_t = (F.binary_cross_entropy(gw, torch.zeros_like(gw), reduction="none") * tm).sum() / tm.sum().clamp(min=1.0)
                gu = (gw * cm).sum() / cm.sum().clamp(min=1.0)
                out.append(l_t + 0.2 * (gu - 0.22).clamp(min=0.0))
            elif gw is not None:
                tgt = torch.tensor(content, device=gw.device, dtype=gw.dtype).view(1, -1, 1)
                out.append(F.binary_cross_entropy(gw, tgt))
            if recs is not None and m.any() and mem.last_x_in is not None:
                recs.append((li, mem.last_x_in[0, :-1][m], ids[0, 1:][m]))
    return out


def recall_loss(w: QwenMemoryWrapper, recs: list, max_pos: int = 384) -> torch.Tensor:
    """From the FINAL memory state (after all sessions / fades), every told token must recall its successor
    (each memory layer from its own inputs)."""
    import torch.nn.functional as F
    from train_v3 import _lm_decode
    mems = getattr(w, "mems", [w.memory])
    tot = 0.0
    for li, mem in enumerate(mems):
        rs = [r for r in recs if r[0] == li]
        if not rs or mem._grad_state is None:
            continue
        x = torch.cat([r[1] for r in rs], 0)
        y = torch.cat([r[2] for r in rs], 0)
        if x.shape[0] > max_pos:
            idx = torch.randperm(x.shape[0], device=x.device)[:max_pos]
            x, y = x[idx], y[idx]
        M = mem._grad_state[0][0]
        read = mem.fast_out(torch.einsum("ij,nj->ni", M, mem._feat(x, query=True)))
        tot = tot + F.cross_entropy(_lm_decode(w, read), y)
    return tot / len(mems)


_THAI_RE = None


def make_note(q: str, a: str, val, ep: dict | None = None) -> str:
    """Recall note written inside <think> before the answer (v5c_think): what the user told me, or that they did not."""
    global _THAI_RE
    import re
    _THAI_RE = _THAI_RE or re.compile(r"[\u0E00-\u0E7F]")
    notes = (ep or {}).get("notes", {})
    if q in notes:
        return notes[q]
    th = bool(_THAI_RE.search(q + a))
    if a.startswith(NEVER_TOLD) or "haven't told me" in a:
        return "ผู้ใช้ยังไม่เคยบอกเรื่องนี้" if th else "The user has not told me this."
    told = val if val else a
    return f"ผู้ใช้เคยบอกไว้: {told}" if th else f"The user told me: {told}"


def encode_think(tok, q: str, note: str, a: str, dev: str, max_len: int = 320):
    from train_nested import _chat
    p = _chat(tok, q)
    p = p[: p.rindex("<think>") + len("<think>")]
    p_ids = tok(p, add_special_tokens=False).input_ids
    t_ids = tok("\n" + note + "\n</think>\n\n" + a + "<|im_end|>", add_special_tokens=False).input_ids
    ids = (p_ids + t_ids)[:max_len]
    lbl = ([-100] * len(p_ids) + t_ids)[:max_len]
    return torch.tensor([ids], device=dev), torch.tensor([lbl], device=dev)


def close_think_ce(logits, ids):
    """General chat in think mode: right after <think> the model must close it at once ("\n\n</think>\n\n")."""
    import torch.nn.functional as F
    row = ids[0].tolist()
    if 248068 not in row:
        return torch.tensor(0.0, device=logits.device)
    i = row.index(248068)
    return F.cross_entropy(logits[0, i:i + 3].float(), ids[0, i + 1:i + 4])


LAM_JEPA = float(os.environ.get("LAM_JEPA", 0.0))   # v8+: latent (meaning-space) recall loss weight
# v14 (2026-12-01): context-teacher distillation. The ORIGINAL Qwen (memory + LoRA off) sees the told messages IN ITS
# PROMPT and answers; if its answer contains the right value, the memory model (messages only in memory) is trained on
# that answer: CE on its tokens + KL to the teacher's full next-token distribution at every answer position.
CTX_KD = float(os.environ.get("CTX_KD", 0.0))
CTX_KD_MAX_CTX = int(os.environ.get("CTX_KD_MAX_CTX", 1200))      # teacher context token cap
CTX_KD_STATS = {"tried": 0, "used": 0, "never_tried": 0, "never_used": 0}
# v15 (2026-12-01): on-policy KL (the student samples its own answer from memory; the teacher scores every token of it)
# + never-told questions (a fact from another chat; the teacher, told to say so when the answer is not in what the user
# said, must refuse; only refusals are distilled). Both opt-in.
CTX_ONPOLICY = float(os.environ.get("CTX_ONPOLICY", 0.0))
CTX_NEVER = float(os.environ.get("CTX_NEVER", 0.0))          # prob. of adding one never-told question per multifact episode
CTX_INSTR = os.environ.get("CTX_INSTR", "0") == "1"
REFUSAL_TH = ("คุณยังไม่ได้บอกเรื่องนี้กับผมเลยครับ", "ผมไม่ทราบครับ คุณยังไม่เคยบอกเรื่องนี้", "เรื่องนี้คุณยังไม่ได้บอกผมครับ")
REFUSAL_EN = ("You haven't told me that yet.", "I don't know — you haven't mentioned that to me.", "You never told me that.")
# v15b (2026-12-01, user insight: output logits only teach OUTPUT; the original Qwen has no memory layer, so its knowledge
# of the told fact sits in its HIDDEN STATES, put there by attention over the context). Hidden-state distillation: the
# teacher (original Qwen, told messages IN the prompt) and the student (messages only in memory) read the same question +
# gold answer; at every answer position, the student's hidden state right after the memory layer (and deeper) must match
# the teacher's. LoRA after the memory cannot touch the layer-19 input, so only the memory can close that gap.
CTX_HID = float(os.environ.get("CTX_HID", 0.0))
CTX_HID_LAYERS = [int(x) for x in os.environ.get("CTX_HID_LAYERS", "19,21").split(",") if x]   # hidden_states index
# v15b (2026-12-01, teacher layer probe): only ~1/4 of the context-induced hidden change is about the fact; it is readable
# at L20+ at the position that predicts the value. "contrast" mode: the MEMORY'S CONTRIBUTION at that position
# (student hidden with memory - without memory) must point along (teacher with the TRUE value in context - teacher with a
# SWAPPED value in context): generic effects of having a context cancel, only the fact direction remains.
CTX_HID_MODE = os.environ.get("CTX_HID_MODE", "full")
# v17 (2026-12-02, oracle test): one fact told ALONE (iso) is recalled .61-.77; told with 6-8 others .27, and an oracle
# fixed-size M fitted to the model's own read queries reaches .53 -> capacity is fine, the WRITE is not superposable.
# Interference distillation: in a multi-fact episode, the memory read (L18 y_fast, + hidden at CTX_ISO_LAYERS) at fact i's
# question/answer positions must match what the SAME model reads when only fact i's ~60-char window was told.
CTX_ISO = float(os.environ.get("CTX_ISO", 0.0))
CTX_ISO_HID = float(os.environ.get("CTX_ISO_HID", 0.5))           # weight of the hidden-state part (vs. the read part)
CTX_ISO_LAYERS = [int(x) for x in os.environ.get("CTX_ISO_LAYERS", "20,21").split(",") if x]
ISO_WIN = 60
# v18 (2026-12-02, oracle + Larimar-style insight): read queries do not match write keys (key collision .76-.86, ridge
# write useless). Key-alignment InfoNCE at layer 18: the query at the position that predicts the value's first token must
# pick, among ALL keys written in the episode (k of token t-1 for each told token t), the key that preceded that value.
CTX_KALIGN = float(os.environ.get("CTX_KALIGN", 0.0))
# v20 (2026-12-02, Gemini Carbon review): read-side found/not-found (Model MEM_ABSTAIN) + training signals.
PF_LOSS = os.environ.get("PF_LOSS", "0") == "1"          # BCE(p_found@answer-start): never->0 (w .5), told->1 (w .3)
WGATE_SPARSE = os.environ.get("WGATE_SPARSE", "0") == "1"  # no forced write on every user token: BCE->0 on template only + hinge
HARD_NEG = float(os.environ.get("HARD_NEG", 0.0))
NEARMISS_P = float(os.environ.get("NEARMISS_P", 0.0))     # v21: use the episode's own near-miss question + "not told X, but told Y" answer        # share of never-told questions picked by word overlap with told ones
KALIGN_TAU = float(os.environ.get("KALIGN_TAU", 0.1))


def iso_window(msgs: list, v: str):
    """Same window as ops/evals/oracle_test.py: ~60 chars before the value, cut at a word boundary, up to the value."""
    for m in msgs:
        i = m.find(v)
        if i >= 0:
            lo = max(0, i - ISO_WIN)
            sp = m.rfind(" ", 0, lo + 1) if lo > 0 else -1
            lo = sp + 1 if sp >= 0 and i - sp <= ISO_WIN + 25 else lo
            return m[lo:i + len(v)]
    return None


_ISO_BUF = ("M", "S", "slot_values", "expert_strength", "ep_x", "ep_s")


@torch.no_grad()
def _iso_teacher(w, window: str, ids: torch.Tensor):
    """Teacher = the same model whose memory holds ONLY `window` (no other facts). Returns (L18 y_fast, hidden_states)
    on `ids`. All memory buffers and grad states are restored afterwards."""
    from train_nested import _chat
    mems = getattr(w, "mems", [w.memory])
    tok = w.tokenizer
    # swap in CLONED buffers for the teacher (never mutate the originals in place: the student graph still holds
    # e.g. expert_strength[e] and would fail backward with a version-counter error)
    saved = [({k: m._buffers[k] for k in _ISO_BUF}, m.__dict__.get("_grad_state"), m.keep_grad_state) for m in mems]
    for m in mems:
        for k in _ISO_BUF:
            m._buffers[k] = m._buffers[k].clone()
    try:
        for m in mems:
            m.__dict__["_grad_state"] = None
        w.memory.reset_memory()
        enc = tok(_chat(tok, window), return_tensors="pt", add_special_tokens=False, truncation=True, max_length=140)
        w.model(input_ids=enc.input_ids.to(ids.device))
        w.memory.consolidate()
        cap = []   # last_y_fast is only set under grad -> capture the L18 fast read from fast_out directly
        hk = w.memory.fast_out.register_forward_hook(lambda mod, inp, o: cap.append(o) if o.dim() == 3 and o.shape[1] == ids.shape[1] else None)
        try:
            out = w.model(input_ids=ids, output_hidden_states=True)
        finally:
            hk.remove()
        y = cap[0] if cap else None
        return (y.detach().float() if y is not None else None), [h.detach().float() for h in out.hidden_states]
    finally:
        for m, (buf, gs, kg) in zip(mems, saved):
            for k in _ISO_BUF:
                m._buffers[k] = buf[k]
            m.__dict__["_grad_state"] = gs


@torch.no_grad()
def _ctx_teacher_hidden(w, ctx: str, ans_ids: list, q: str, dev: str) -> list:
    """Teacher hidden states (selected layers) at the last len(ans_ids)+1 positions: told messages in the prompt."""
    from train_nested import _chat
    tok = w.tokenizer
    c_ids = tok(ctx, add_special_tokens=False).input_ids
    if len(c_ids) > CTX_KD_MAX_CTX:
        ctx = tok.decode(c_ids[-CTX_KD_MAX_CTX:])
    t_prompt = tok(_chat(tok, "Things the user told you earlier:\n" + ctx + "\n\n" + q), add_special_tokens=False).input_ids
    with original_qwen(w):
        hs = w.model(input_ids=torch.tensor([t_prompt + ans_ids], device=dev), output_hidden_states=True).hidden_states
    n = len(ans_ids) + 1
    return [hs[li][0, -n:].float() for li in CTX_HID_LAYERS]
REFUSE_MARKS = ("ไม่ได้บอก", "ไม่ทราบ", "ไม่รู้", "ไม่แน่ใจ", "ยังไม่เคย", "ไม่มีข้อมูล", "ไม่ได้ระบุ", "ไม่ได้แจ้ง", "ไม่ได้กล่าว",
                "ไม่ได้เล่า", "ไม่เคยบอก", "didn't tell", "did not tell", "haven't told", "have not told", "don't know",
                "do not know", "not sure", "no information", "haven't mentioned", "didn't mention", "not mentioned",
                "not aware", "don't have", "do not have", "never told", "never mentioned")


@torch.no_grad()
def _ctx_teacher(w, ctx: str, q: str, val: str | None, dev: str):
    """Teacher answer ids + its logits over them, or None when the teacher misses the value.
    val=None: never-told question -> accepted only when the teacher refuses."""
    from train_nested import _chat
    tok = w.tokenizer
    c_ids = tok(ctx, add_special_tokens=False).input_ids
    if len(c_ids) > CTX_KD_MAX_CTX:
        ctx = tok.decode(c_ids[-CTX_KD_MAX_CTX:])
    instr = ("\n(If the answer is not in what the user told you, say that the user has not told you.)" if CTX_INSTR else "")
    t_prompt = tok(_chat(tok, "Things the user told you earlier:\n" + ctx + instr + "\n\n" + q),
                   add_special_tokens=False).input_ids
    eos = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    eos = [e for e in eos if isinstance(e, int)]
    with original_qwen(w):
        t_in = torch.tensor([t_prompt], device=dev)
        gen = w.model.generate(input_ids=t_in, max_new_tokens=40, do_sample=False, eos_token_id=eos)
        ans = gen[0, len(t_prompt):].tolist()
        cut = next((i for i, t in enumerate(ans) if t in eos), None)
        ans = ans[:cut + 1] if cut is not None else ans
        txt = tok.decode(ans, skip_special_tokens=True).lower() if ans else ""
        key = "tried" if val is not None else "never_tried"
        CTX_KD_STATS[key] += 1
        ok = bool(ans) and ((val.lower() in txt) if val is not None else any(r.lower() in txt for r in REFUSE_MARKS))
        if not ok:
            return None
        ref = w.model(input_ids=torch.tensor([t_prompt + ans], device=dev)).logits[0, len(t_prompt) - 1:-1].float()
    CTX_KD_STATS["used" if val is not None else "never_used"] += 1
    return ans, ref, t_prompt


@torch.no_grad()
def _student_sample(w, q: str, dev: str, max_new: int = 40) -> list:
    """The student's own answer from its CURRENT memory (no writes, state restored), sampled at T=1."""
    from train_nested import _chat
    tok = w.tokenizer
    mems = getattr(w, "mems", [w.memory])
    saved = [(m._grad_state, m.online_update) for m in mems]
    for m in mems:
        m.online_update = False
    try:
        p = tok(_chat(tok, q), add_special_tokens=False).input_ids
        eos = [e for e in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")) if isinstance(e, int)]
        gen = w.model.generate(input_ids=torch.tensor([p], device=dev), max_new_tokens=max_new, do_sample=True,
                               temperature=1.0, top_p=0.95, eos_token_id=eos)
        ans = gen[0, len(p):].tolist()
        cut = next((i for i, t in enumerate(ans) if t in eos), None)
        return ans[:cut + 1] if cut is not None else ans
    finally:
        for m, (st, ou) in zip(mems, saved):
            m.__dict__["_grad_state"] = st
            m.online_update = ou


@torch.no_grad()
def _value_targets(w: QwenMemoryWrapper, val: str, dev: str) -> list:
    """JEPA target: what the ORIGINAL Qwen means by the value, at each memory layer's depth (memory bypassed, the
    frozen backbone plays the role of JEPA's target encoder). Same target whatever language / wording the question used."""
    ids = w.tokenizer(" " + val, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    w.bypass_memory = True
    try:
        with original_qwen(w):
            hs = w.model(input_ids=ids, output_hidden_states=True).hidden_states
    finally:
        w.bypass_memory = False
    layers = [w.hook_layer_idx] + [int(li) for li in getattr(w, "extra_memories", {})]
    return [torch.nn.functional.normalize(hs[li + 1][0].float().mean(0), dim=-1) for li in layers]


def qa_loss_multi(w: QwenMemoryWrapper, q: str, a: str, dev: str, lam_read: float = 1.0, note: str | None = None,
                  val: str | None = None, ctx: str | None = None, never: bool = False, iso: str | None = None, kal=None, told_vals=()):
    """train_v3.qa_loss generalised to several memory layers (gates + read loss on every layer).
    v8: + JEPA loss -- the memory read at the moment the answer starts must point at the MEANING of the value."""
    import torch.nn.functional as F
    from train import GENERAL_TEXTS_TH, encode_qa
    from train_nested import _chat
    from train_v3 import _lm_decode
    mems = getattr(w, "mems", [w.memory])
    tok = w.tokenizer
    w.bypass_memory = False
    think = bool(getattr(w.cfg, "think_recall", False))
    teach = _ctx_teacher(w, ctx, q, None if never else val, dev) if (CTX_KD > 0 and ctx and (val or never) and not think) else None
    if never and teach is None and CTX_KD > 0:   # v14/v15 teacher path only; v20 never items train on the canned refusal
        return None, {}
    if teach is not None:   # v14: train on the context-teacher's own answer
        p_ids = tok(_chat(tok, q), add_special_tokens=False).input_ids
        ids = torch.tensor([p_ids + teach[0]], device=dev)
        lbl = torch.tensor([[-100] * len(p_ids) + teach[0]], device=dev)
    else:
        ids, lbl = encode_think(tok, q, note or make_note(q, a, None), a, dev) if think else encode_qa(tok, q, a, dev)
    use_hid = CTX_HID > 0 and ctx and val and not never and not think and (lbl != -100).any()
    use_iso = CTX_ISO > 0 and iso and not never and not think and teach is None and (lbl != -100).any()
    out_m = w.model(input_ids=ids, labels=lbl, output_hidden_states=bool(use_hid or use_iso))
    g_r = [m.last_gate for m in mems]
    g_w = [m.last_write_gate for m in mems]
    ys = [m.last_y_fast for m in mems]
    xq_saved = mems[0].last_x_in                 # v18: L18 inputs of THIS forward (later forwards overwrite last_x_in)
    pfs = [getattr(m, "last_p_found", None) for m in mems]
    kd = torch.tensor(0.0, device=dev)
    if teach is not None:
        p0 = ids.shape[1] - len(teach[0]) - 1
        kd = F.kl_div(F.log_softmax(out_m.logits[0, p0:-1].float(), -1), F.log_softmax(teach[1], -1),
                      log_target=True, reduction="batchmean")
    hid = torch.tensor(0.0, device=dev)
    if use_hid and CTX_HID_MODE == "contrast":
        a0 = int((lbl[0] != -100).nonzero()[0])
        ans_ids = ids[0, a0:].tolist()
        vt = [tok(val, add_special_tokens=False).input_ids[:1], tok(" " + val, add_special_tokens=False).input_ids[:1]]
        vpos = next((j for j in range(len(ans_ids)) if [ans_ids[j]] in vt), None)
        import multifact as _mf
        others = [g["value"] for sc in random.sample(_mf.MULTIFACT, min(8, len(_mf.MULTIFACT))) for g in sc["facts"]
                  if g["value"].lower() != val.lower()] if _mf.MULTIFACT else []
        if vpos is not None and others and val in ctx:
            ctx_cf = ctx.replace(val, random.choice(others))
            t_true = _ctx_teacher_hidden(w, ctx, ans_ids, q, dev)
            t_cf = _ctx_teacher_hidden(w, ctx_cf, ans_ids, q, dev)
            n = len(ans_ids) + 1
            pp = -n + vpos                                   # position whose output predicts the value's first token
            with torch.no_grad():                            # the same student WITHOUT its memory (LoRA kept)
                for m in mems:
                    m.online_update = False
                w.bypass_memory = True
                try:
                    h_nm = w.model(input_ids=ids, output_hidden_states=True).hidden_states
                finally:
                    w.bypass_memory = False
                    for m in mems:
                        m.online_update = True
            k = 0
            for tt, tc, li in zip(t_true, t_cf, CTX_HID_LAYERS):
                u = out_m.hidden_states[li][0, pp].float() - h_nm[li][0, pp].float()
                d = (tt[pp] - tc[pp]).float()
                if d.norm() > 1e-4:
                    hid = hid + (1.0 - F.cosine_similarity(u, d, dim=0)); k += 1
            hid = hid / max(1, k)
    elif use_hid:
        a0 = int((lbl[0] != -100).nonzero()[0])            # first answer token; positions a0-1 .. end-1 carry it
        ans_ids = ids[0, a0:].tolist()
        t_hs = _ctx_teacher_hidden(w, ctx, ans_ids, q, dev)
        n = len(ans_ids) + 1
        for th, li in zip(t_hs, CTX_HID_LAYERS):
            sh = out_m.hidden_states[li][0, -n:].float()
            hid = hid + (1.0 - F.cosine_similarity(sh, th, dim=-1)).mean()
        hid = hid / len(CTX_HID_LAYERS)
    kd_on = torch.tensor(0.0, device=dev)
    if teach is not None and CTX_ONPOLICY > 0:
        # v15 on-policy: the teacher scores the student's OWN sampled answer token by token (reverse of SFT: the
        # student is corrected exactly where it goes wrong, incl. inventing a value or not admitting it was not told)
        s_ans = _student_sample(w, q, dev)
        if s_ans:
            sp = tok(_chat(tok, q), add_special_tokens=False).input_ids
            with torch.no_grad(), original_qwen(w):
                t_log = w.model(input_ids=torch.tensor([teach[2] + s_ans], device=dev)).logits[0, len(teach[2]) - 1:-1].float()
            s_log = w.model(input_ids=torch.tensor([sp + s_ans], device=dev)).logits[0, len(sp) - 1:-1].float()
            kd_on = F.kl_div(F.log_softmax(s_log, -1), F.log_softmax(t_log, -1), log_target=True, reduction="batchmean")
    tgt = lbl[:, 1:]
    msk = tgt != -100
    read = torch.tensor(0.0, device=dev)
    if msk.any():
        for y in ys:
            if y is not None:
                read = read + F.cross_entropy(_lm_decode(w, y[:, :-1][msk]), tgt[msk])
        read = read / len(mems)
    gen_q = random.choice(["เมืองหลวงของประเทศไทยคือที่ไหน", "น้ำเดือดที่อุณหภูมิกี่องศาเซลเซียส",
                           "ดวงอาทิตย์ขึ้นทางทิศใด", "ภาษาไพทอนนิยมใช้ในงานด้านใด"] + GENERAL_TEXTS_TH)
    gen_in = tok(_chat(tok, gen_q), return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    out_g = w.model(input_ids=gen_in).logits
    g_rg = [m.last_gate for m in mems]
    g_wg = [m.last_write_gate for m in mems]
    with torch.no_grad(), original_qwen(w):
        ref = w.model(input_ids=gen_in).logits
    kl = F.kl_div(F.log_softmax(out_g.float(), -1), F.log_softmax(ref.float(), -1), log_target=True, reduction="batchmean")
    gate = 0.0
    for gr, gw, grg, gwg in zip(g_r, g_w, g_rg, g_wg):
        hinge = 0.0 if (never and os.environ.get("MEM_ABSTAIN", "") == "gate") else (0.85 - gr.max()).clamp(min=0.0)
        gate = gate + (F.binary_cross_entropy(grg, torch.zeros_like(grg)) + hinge
                       + 1.5 * F.binary_cross_entropy(gw, torch.zeros_like(gw))
                       + 1.0 * F.binary_cross_entropy(gwg, torch.zeros_like(gwg)))
    gate = gate / len(mems)
    iso_l = torch.tensor(0.0, device=dev)
    if use_iso:
        a0 = int((lbl[0] != -100).nonzero()[0])
        pos = slice(max(0, a0 - 12), ids.shape[1])          # end of the question + the whole answer
        y_s = ys[0]
        y_t, h_t = _iso_teacher(w, iso, ids)
        if y_s is not None and y_t is not None:
            ys_, yt_ = y_s[0, pos].float(), y_t[0, pos]
            iso_l = ((ys_ - yt_).pow(2).sum(-1) / yt_.pow(2).sum(-1).clamp(min=1e-6)).mean()
        if CTX_ISO_HID > 0:
            hl = 0.0
            for li in CTX_ISO_LAYERS:
                hl = hl + (1.0 - F.cosine_similarity(out_m.hidden_states[li][0, pos].float(), h_t[li][0, pos], dim=-1)).mean()
            iso_l = iso_l + CTX_ISO_HID * hl / max(1, len(CTX_ISO_LAYERS))
    pf_l = torch.tensor(0.0, device=dev)
    pf_info = {}
    if PF_LOSS and (lbl != -100).any() and (never or val) and not think and teach is None:
        p0 = int((lbl[0] != -100).nonzero()[0]) - 1
        ps = [pf[0, p0, 0] for pf in pfs if pf is not None and pf.shape[1] == ids.shape[1]]
        if ps:
            pv = torch.stack(ps).clamp(1e-4, 1 - 1e-4)
            pf_l = (0.5 * -torch.log1p(-pv).mean()) if never else (0.3 * -torch.log(pv).mean())
            pf_info["pf_never" if never else "pf_told"] = float(pv.mean())
        if never and told_vals:      # unlikelihood: a refusal must not start with a value that WAS told
            lp0 = F.log_softmax(out_m.logits[0, p0:p0 + 1].float(), -1)   # do not START the answer with a told value
            for v in told_vals:
                vid = tok(v, add_special_tokens=False).input_ids[:1] + tok(" " + v, add_special_tokens=False).input_ids[:1]
                if vid:
                    pvv = lp0.exp()[:, vid].sum(-1).clamp(max=0.999)
                    pf_l = pf_l - 0.5 * torch.log1p(-pvv).mean()
    kal_l = torch.tensor(0.0, device=dev)
    if kal is not None and val and not never and not think and teach is None and (lbl != -100).any():
        X_w, nxt = kal                                          # L18 key-side inputs x[t-1] (N, d) and their next ids (N,)
        a0 = int((lbl[0] != -100).nonzero()[0])
        ans_ids = ids[0, a0:].tolist()
        vt = {t for t in (tok(val, add_special_tokens=False).input_ids[:1] + tok(" " + val, add_special_tokens=False).input_ids[:1])}
        vpos = next((j for j in range(len(ans_ids)) if ans_ids[j] in vt), None)
        pos_idx = [i for i, t in enumerate(nxt.tolist()) if t in vt]
        x_q = xq_saved
        if vpos is not None and pos_idx and x_q is not None:
            m0 = mems[0]
            qv = m0._feat(x_q[0, a0 + vpos - 1], query=True)          # query that must fetch the value's first token
            K = m0._feat(X_w, query=False)                             # (N, dk)
            lg = (K @ qv) / KALIGN_TAU
            kal_l = torch.logsumexp(lg, 0) - torch.logsumexp(lg[pos_idx], 0)   # multi-positive InfoNCE
    total = out_m.loss + lam_read * read + 0.5 * kl + 0.8 * gate + CTX_KD * kd + CTX_ONPOLICY * kd_on + CTX_HID * hid + CTX_ISO * iso_l + CTX_KALIGN * kal_l + pf_l
    jepa = torch.tensor(0.0, device=dev)
    if LAM_JEPA > 0 and val and (lbl != -100).any():
        p = int((lbl[0] != -100).nonzero()[0]) - 1          # position whose output predicts the first answer token
        tgts = _value_targets(w, val, dev)
        n = 0
        for y, t in zip(ys, tgts):
            if y is not None and p >= 0:
                jepa = jepa + 1.0 - torch.nn.functional.cosine_similarity(y[0, p].float(), t, dim=0)
                n += 1
        jepa = jepa / max(1, n)
        total = total + LAM_JEPA * jepa
    if think:
        total = total + 0.5 * close_think_ce(out_g, gen_in)
    return total, {"lm": float(out_m.loss), "read": float(read), "kl": float(kl), "g_read": float(g_r[0].mean()),
                   "g_gen": float(sum(g.mean() for g in g_rg) / len(mems)), "jepa": float(jepa), "kd": float(kd), "kd_on": float(kd_on), "hid": float(hid), "iso": float(iso_l), "kal": float(kal_l), "pf": float(pf_l), **pf_info}


def fusion_turn_loss(w: QwenMemoryWrapper, q: str, note: str, ans: str, dev: str):
    """v5d: memory must produce the recall note (CE + read loss on the note span inside <think>); the answer after
    the note must stay what the ORIGINAL Qwen would say with that note in context (KL, no CE on foreign text)."""
    import torch.nn.functional as F
    from train_v3 import _lm_decode
    mems = getattr(w, "mems", [w.memory])
    tok = w.tokenizer
    w.bypass_memory = False
    ids, lbl = encode_think(tok, q, note, ans, dev, max_len=640)
    lab = lbl[0].tolist()
    if all(x == -100 for x in lab):
        return None, {}
    start = next(i for i, x in enumerate(lab) if x != -100)
    row = ids[0].tolist()
    close = row.index(248069, start) if 248069 in row[start:] else len(row) - 2
    end = min(close + 2, len(row))
    out = w.model(input_ids=ids)
    logits = out.logits[0]
    g_r = [m.last_gate for m in mems]
    ys = [m.last_y_fast for m in mems]
    tgt = ids[0, start:end]
    ce = F.cross_entropy(logits[start - 1:end - 1].float(), tgt)
    read = torch.tensor(0.0, device=dev)
    for y in ys:
        if y is not None:
            read = read + F.cross_entropy(_lm_decode(w, y[0, start - 1:end - 1]), tgt)
    read = read / len(mems)
    kl = torch.tensor(0.0, device=dev)
    if end < len(row) - 1:
        with torch.no_grad(), original_qwen(w):
            ref = w.model(input_ids=ids).logits[0]
        kl = F.kl_div(F.log_softmax(logits[end - 1:-1].float(), -1), F.log_softmax(ref[end - 1:-1].float(), -1),
                      log_target=True, reduction="batchmean")
    gate = sum((0.85 - g.max()).clamp(min=0.0) for g in g_r if g is not None) / len(mems)
    lam_note = float(os.environ.get("LAM_NOTE", 1.0))   # v5d3: weight of the recall-note CE + read loss
    total = lam_note * (ce + read) + 1.0 * kl + 0.5 * gate
    return total, {"lm": float(ce), "read": float(read), "kl": float(kl), "g_read": float(g_r[0].mean())}


def run_fusion(w: QwenMemoryWrapper, ep: dict, dev: str, max_msgs: int = 10, max_turns: int = 3):
    """Earlier chats -> memory; then the new chat turn by turn: loss on (turn -> recall note, answer kept original),
    and the user's turn is written to memory before the next one (later turns may refer back to it)."""
    conv = ep["fusion"]
    mems = getattr(w, "mems", [w.memory])
    w.memory.reset_memory()
    wl, budget = [], max_msgs
    for i, s in enumerate(conv["memory_sessions"]):
        if budget <= 0:
            break
        msgs = [m for m in s if isinstance(m, str)][:budget]
        budget -= len(msgs)
        if i > 0:
            _fade(w, ep["gaps"][min(i, len(ep["gaps"]) - 1)])
        wl += write_messages_rec(w, msgs, dev, None)
        w.memory.consolidate()
    _fade(w, ep.get("final_gap", 0))
    tot, n, info = torch.tensor(0.0, device=dev), 0, {}
    for t in conv["turns"][:max_turns]:
        if not all(isinstance(t.get(k), str) for k in ("user", "recall_note", "reference_answer")):
            break
        saved = [tuple(x.clone() for x in m._grad_state) if m._grad_state is not None else None for m in mems]
        l, info_t = fusion_turn_loss(w, t["user"], t["recall_note"], t["reference_answer"], dev)
        for m, st in zip(mems, saved):   # the question's own forward must not count as a memory write
            m.__dict__["_grad_state"] = st
        if l is not None:
            tot, n = tot + l, n + 1
            info = info_t
        wl += write_messages_rec(w, [t["user"]], dev, None)
    tot = tot / max(1, n)
    if wl:
        tot = tot + 0.8 * sum(wl) / len(wl)
    info["rec"] = 0.0
    return tot, info


@torch.no_grad()
def fusion_check(w: QwenMemoryWrapper, convs: list, n: int = 12, max_turns: int = 3) -> dict:
    """Held-out multi-turn check: replay earlier chats into memory, then answer the new chat turn by turn
    (each user turn is written to memory afterwards). inc = reply (incl. think) has >= 1 must_include item;
    avoid = final reply contains a must_avoid item (whole-word-ish match)."""
    import re
    from eval_nested import _feed
    inc = tot = viol = 0
    for conv in convs[:n]:
        w.memory.reset_memory()
        for s in conv["memory_sessions"]:
            for m in s:
                if isinstance(m, str):
                    _feed(w, m)
            w.end_session()
        for t in conv["turns"][:max_turns]:
            if not isinstance(t.get("user"), str):
                break
            ans = w.generate(t["user"], max_new_tokens=96, update_memory=False)
            full = (getattr(w, "last_think", "") + " " + ans).lower()
            items = [k for k in (t.get("must_include") or []) if isinstance(k, str) and k.strip()]
            if items:
                tot += 1
                inc += int(any(k.lower() in full for k in items))
            for k in t.get("must_avoid") or []:
                if isinstance(k, str) and len(k) > 2 and re.search(r"(?<![\w])" + re.escape(k.lower()) + r"(?![\w])", ans.lower()):
                    viol += 1
                    break
            _feed(w, t["user"])
    return {"fusion_inc": round(inc / max(1, tot), 3), "fusion_avoid": round(viol / max(1, tot), 3)}


# ---------------------------------------------------------------------------- reference = ORIGINAL Qwen
from contextlib import contextmanager


@contextmanager
def original_qwen(w: QwenMemoryWrapper):
    """Memory bypassed AND LoRA switched off -> exactly the original Qwen (reference for KL / baselines)."""
    import train_nested
    old = train_nested.LoRALinear.enabled
    w.bypass_memory = True
    train_nested.LoRALinear.enabled = False
    try:
        yield
    finally:
        w.bypass_memory = False
        train_nested.LoRALinear.enabled = old


# ---------------------------------------------------------------------------- LoRA unfreeze (layers after memory)
def add_lora_all(w: QwenMemoryWrapper, rank: int, start_layer: int) -> list:
    """Wrap EVERY nn.Linear (attention / linear-attention / MLP) of decoder layers >= start_layer with LoRA."""
    import torch.nn as nn
    from train_nested import LoRALinear
    mods = []
    for li, layer in enumerate(w.model.model.layers):
        if li < start_layer:
            continue
        for name, child in list(layer.named_modules()):
            for cname, sub in list(child.named_children()):
                if isinstance(sub, nn.Linear) and not isinstance(sub, LoRALinear):
                    lm = LoRALinear(sub, rank=rank, alpha=2.0 * rank)
                    lm.A.data = lm.A.data.to(torch.float32)
                    lm.B.data = lm.B.data.to(torch.float32)
                    setattr(child, cname, lm)
                    mods.append(lm)
    return mods


@torch.no_grad()
def merged_state_dict(w: QwenMemoryWrapper) -> dict:
    """State dict with LoRA folded into the base weights (plain Qwen keys) -> still ONE ordinary model file."""
    from train_nested import LoRALinear
    sd = w.model.state_dict()
    for name, mod in w.model.named_modules():
        if isinstance(mod, LoRALinear):
            wt = mod.base.weight
            sd[f"{name}.weight"] = (wt.float() + (mod.B @ mod.A) * mod.scale).to(wt.dtype)
            if mod.base.bias is not None:
                sd[f"{name}.bias"] = mod.base.bias
            for k in (f"{name}.base.weight", f"{name}.base.bias", f"{name}.A", f"{name}.B"):
                sd.pop(k, None)
    return sd


def save_model(w: QwenMemoryWrapper, path) -> None:
    from pathlib import Path as _P
    p = _P(path)
    tmp = p.with_suffix(".pt.tmp")
    torch.save(merged_state_dict(w), tmp)
    tmp.replace(p)


# ---------------------------------------------------------------------------- v4.1: keep normal chat intact
# Training-only general prompts (the chat-return eval uses different ones: eval_chat_return.GENERAL / CHITCHAT).
GEN_PROMPTS_TH = [
    "อธิบายการสังเคราะห์แสงแบบง่ายๆ หน่อย", "ทำไมท้องฟ้าถึงเป็นสีฟ้า", "แนะนำวิธีนอนหลับให้สบายขึ้น", "ช่วยเขียนกลอนสั้นๆ เรื่องฝนให้หน่อย",
    "สรุปประวัติสงกรานต์สั้นๆ", "ช่วยแนะนำที่เที่ยวในเชียงใหม่", "อยากลดน้ำหนักควรกินอะไร", "เขียนอีเมลลางานป่วยให้หน่อย",
    "แมวกับหมาต่างกันยังไงในการเลี้ยง", "อธิบาย AI คืออะไรให้เด็กฟัง", "ช่วยคิดชื่อร้านกาแฟเก๋ๆ ให้หน่อย", "วิธีออมเงินสำหรับมือใหม่",
    "ทำไมเราต้องดื่มน้ำวันละหลายแก้ว", "แนะนำซีรีส์เกาหลีสนุกๆ", "สอนต้มมาม่าให้อร่อย", "ช่วยแปลประโยค good morning เป็นไทย",
    "โลกหมุนรอบดวงอาทิตย์ใช้เวลากี่วัน", "ช้างเป็นสัตว์ประจำชาติของประเทศอะไร", "ภูเขาที่สูงที่สุดในโลกชื่ออะไร", "มหาสมุทรที่ใหญ่ที่สุดคืออะไร",
    "เขียนโปรแกรม Python พิมพ์ Hello World", "หัวใจคนเรามีกี่ห้อง", "ช่วยให้กำลังใจคนที่สอบตกหน่อย", "เล่านิทานสั้นๆ ก่อนนอนให้ฟัง",
    "ข้อดีของการอ่านหนังสือคืออะไร", "วิธีดูแลต้นไม้ในห้อง", "ทำไมใบไม้ถึงเปลี่ยนสี", "แนะนำเกมเล่นกับเพื่อนสนุกๆ",
    "สวัสดีครับ วันนี้เป็นยังไงบ้าง", "ขอบคุณที่ช่วยนะครับ", "เบื่อจัง ทำอะไรดี", "พรุ่งนี้มีสัมภาษณ์งาน ตื่นเต้นมาก",
]


@torch.no_grad()
def build_gen_bank(w: QwenMemoryWrapper, P: "Pools", n_iapp: int = 160, n_msc: int = 80, max_new: int = 64,
                   seed: int = 5) -> list:
    """Reference answers of the ORIGINAL Qwen (memory bypassed) for general / small-talk prompts."""
    from train import GENERAL_TEXTS_TH
    from train_nested import _chat
    rng = random.Random(seed)
    prompts = list(GEN_PROMPTS_TH) + [f"เล่าเกี่ยวกับเรื่องนี้หน่อย: {t}" for t in GENERAL_TEXTS_TH]
    prompts += [x["q"] for x in rng.sample(P.iapp, min(n_iapp, len(P.iapp)))]
    prompts += [d[0] for d in rng.sample(P.msc, min(n_msc, len(P.msc)))]
    tok = w.tokenizer
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
    bank = []
    w.model.eval()
    ctx = original_qwen(w)
    ctx.__enter__()
    try:
        for i in range(0, len(prompts), 16):
            batch = prompts[i:i + 16]
            enc = tok([_chat(tok, p) for p in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(w.cfg.device)
            out = w.model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=eos,
                                   pad_token_id=tok.pad_token_id)
            for p, row in zip(batch, out[:, enc.input_ids.shape[1]:].tolist()):
                ids = [t for t in row if t != tok.pad_token_id]
                if ids:
                    bank.append((p, ids))
    finally:
        ctx.__exit__(None, None, None)
        tok.padding_side = old_side
    print(f"general bank: {len(bank)} prompts with original-Qwen answers", flush=True)
    return bank


def general_loss_multi(w: QwenMemoryWrapper, prompt: str, ref_ids: list, dev: str, leak_vals=()):
    """With personal memory loaded, the answer to an unrelated prompt must stay the ORIGINAL Qwen answer
    (CE on its tokens + full-answer KL), read gates closed, and remembered values must not appear."""
    import torch.nn.functional as F
    from train_nested import _chat
    mems = getattr(w, "mems", [w.memory])
    tok = w.tokenizer
    p_ids = tok(_chat(tok, prompt), add_special_tokens=False).input_ids
    ids = torch.tensor([p_ids + ref_ids], device=dev)
    lbl = torch.tensor([[-100] * len(p_ids) + ref_ids], device=dev)
    out = w.model(input_ids=ids, labels=lbl)
    g_r = [m.last_gate for m in mems]
    with torch.no_grad(), original_qwen(w):
        ref = w.model(input_ids=ids).logits
    a0 = len(p_ids) - 1
    lp = F.log_softmax(out.logits[0, a0:-1].float(), -1)
    kl = F.kl_div(lp, F.log_softmax(ref[0, a0:-1].float(), -1), log_target=True, reduction="batchmean")
    gate = sum(F.binary_cross_entropy(g, torch.zeros_like(g)) for g in g_r if g is not None) / len(mems)
    leak = torch.tensor(0.0, device=dev)
    for v in leak_vals:   # unlikelihood: do not start a remembered value in an unrelated answer
        vid = tok(v, add_special_tokens=False).input_ids[:1] + tok(" " + v, add_special_tokens=False).input_ids[:1]
        if vid:
            pv = lp.exp()[:, vid].sum(-1).clamp(max=0.999)
            leak = leak - torch.log1p(-pv).mean()
    total = 0.5 * out.loss + 1.0 * kl + 0.8 * gate + 0.5 * leak
    if getattr(w.cfg, "think_recall", False):
        total = total + 0.5 * close_think_ce(out.logits, ids)
    return total, {"gen_kl": float(kl), "gen_lm": float(out.loss)}


# ---------------------------------------------------------------------------- multi-session episode
def _fade(w_or_mem, days: float) -> None:
    mems = getattr(w_or_mem, "mems", None) or [w_or_mem]
    if days <= 0:
        return
    for mem in mems:
        if mem._grad_state is None:
            continue
        M, S, V, *rest = mem._grad_state
        mem.__dict__["_grad_state"] = (M * math.exp(-0.05 * days), S * 0.0, V, *rest)
        if mem.__dict__.get("_gfam_grad") is not None:
            mem.__dict__["_gfam_grad"] = mem.__dict__["_gfam_grad"] * math.exp(-0.05 * days)


def run_multi(w: QwenMemoryWrapper, ep: dict, dev: str, lam_rec: float = 0.0):
    if "fusion" in ep:
        return run_fusion(w, ep, dev)
    mems = getattr(w, "mems", [w.memory])
    w.memory.reset_memory()
    wl, recs = [], ([] if (lam_rec > 0 or (CTX_KALIGN > 0 and ep.get("multifact"))) else None)
    for i, s in enumerate(ep["sessions"]):
        if i > 0:
            _fade(w, s["gap"])
        wl += write_messages_rec(w, s["msgs"], dev, recs)
        w.memory.consolidate()
    _fade(w, ep["final_gap"])
    saved = [m._grad_state for m in mems]
    saved_g = [m.__dict__.get("_gfam_grad") for m in mems]
    rec = recall_loss(w, recs) if (recs and lam_rec > 0) else None
    kal = None
    if recs and CTX_KALIGN > 0:
        r0 = [(x, t) for li, x, t in recs if li == 0]
        if r0:
            kal = (torch.cat([x for x, _ in r0]), torch.cat([t for _, t in r0]))
    qa_sum = torch.tensor(0.0, device=dev)
    info: dict = {}
    vals = [v for _, _, v in ep["qa"] if v]
    items = list(ep["qa"]) + list(ep.get("general", []))
    if CTX_NEVER > 0 and ep.get("multifact") and random.random() < CTX_NEVER:
        import multifact as _mf
        told = {f.lower() for _, _, f in ep["qa"] if f}
        pool = [f for sc in random.sample(_mf.MULTIFACT, min(20, len(_mf.MULTIFACT))) for f in sc["facts"]
                if f["value"].lower() not in told]
        if ep.get("never_told") and random.random() < NEARMISS_P:
            pool = []
            items.append(("__NEVER__",) + tuple(random.choice(ep["never_told"])))
        if pool:
            f = random.choice(pool)
            if HARD_NEG > 0 and random.random() < HARD_NEG:   # hard negative: most word overlap with a told question
                tq = [set(q.lower().split()) for q, _, _ in ep["qa"]]
                f = max(pool, key=lambda g: max((len(set(g["question"].lower().split()) & t) for t in tq), default=0))
            items.append(("__NEVER__", f["question"]))
    sequential = ep.get("sequential", False)   # real chat: the state carries on after each question
    for i, item in enumerate(items):
        if not sequential or i == 0:
            for m, st, sg in zip(mems, saved, saved_g):
                m.__dict__["_grad_state"] = tuple(t.clone() for t in st) if st is not None else None
                m.__dict__["_gfam_grad"] = sg
        if item[0] == "__GEN__":
            l, gi = general_loss_multi(w, item[1], item[2], dev, leak_vals=vals)
            info.update(gi)
        elif item[0] == "__NEVER__" and CTX_KD == 0:   # v16: plain SFT on a canned refusal (no teacher, no logit KD)
            th = any("\u0e00" <= ch <= "\u0e7f" for ch in item[1])
            tgt = item[2] if len(item) > 2 else random.choice(REFUSAL_TH if th else REFUSAL_EN)
            l, qi = qa_loss_multi(w, item[1], tgt, dev, lam_read=0.0,
                                  never=PF_LOSS, told_vals=vals if PF_LOSS else ())
            if l is None:
                continue
            info["never_sft"] = float(l)
            if "pf_never" in qi:
                info["pf_never"] = qi["pf_never"]
        elif item[0] == "__NEVER__":
            l, qi = qa_loss_multi(w, item[1], "", dev, ctx="\n".join("- " + m for s_ in ep["sessions"] for m in s_["msgs"]),
                                  never=True, lam_read=0.0)   # no read loss: the memory need not decode a refusal
            if l is None:
                continue
            info.update({("never_" + k): v for k, v in qi.items() if k in ("kd", "kd_on")})
        else:
            l, qi = qa_loss_multi(w, item[0], item[1], dev,
                                  note=make_note(item[0], item[1], item[2] if len(item) > 2 else None, ep),
                                  val=item[2] if len(item) > 2 else None,
                                  ctx="\n".join("- " + m for s_ in ep["sessions"] for m in s_["msgs"]) if (CTX_KD > 0 or CTX_HID > 0) else None,
                                  iso=(iso_window([m for s_ in ep["sessions"] for m in s_["msgs"]], item[2])
                                       if CTX_ISO > 0 and ep.get("multifact") and len(item) > 2 and item[2] and len(vals) >= 2 else None),
                                  kal=kal if (len(item) > 2 and item[2]) else None)
            info.update(qi)
        qa_sum = qa_sum + l
    tot = qa_sum / max(1, len(items))
    info["rec"] = 0.0
    if rec is not None and torch.is_tensor(rec):
        tot = tot + lam_rec * rec
        info["rec"] = float(rec)
    if wl:
        tot = tot + 0.8 * sum(wl) / len(wl)
    return tot, info


# ---------------------------------------------------------------------------- held-out evaluation
@torch.no_grad()
def live_episode(w: QwenMemoryWrapper, ep: dict) -> None:
    from eval_nested import _feed
    mem = w.memory
    mem.reset_memory()
    for i, s in enumerate(ep["sessions"]):
        if i > 0 and s["gap"]:
            mem.forget(days=float(s["gap"]))
        for m in s["msgs"]:
            _feed(w, m)
        w.end_session()
    if ep.get("final_gap"):
        mem.forget(days=float(ep["final_gap"]))


@torch.no_grad()
def heldout_check(w: QwenMemoryWrapper, P: Pools, n: int = 20, seed: int = 777, V=None, assistant: bool = False) -> dict:
    from eval_nested import ABSENT_KEYS
    rng = random.Random(seed)
    mem = w.memory
    mem._grad_state = None
    suites = {
        "copy": lambda: copy_episode(rng),
        "iapp": lambda: iapp_episode(P, rng),
        "babi": lambda: babi_episode(P, rng),
        "synth": lambda: v3_wrap(make_episode("B", rng)),
    }
    if V is not None:   # held-out real-word personal facts (iapp test split + odd hand-list values)
        from personal_facts import personal_episode
        suites["personal"] = lambda: personal_episode(V, rng, absent_p=0.0, en_p=0.25)
    if V is not None and assistant:   # held-out secretary memory: unseen values, contexts and Gemma-31B phrasings
        from assistant_facts import assistant_episode
        suites["assistant"] = lambda: assistant_episode(V, rng, "test", en_p=0.25)
    out, samples = {}, []
    for name, make in suites.items():
        for long in (False, True):
            hit = tot = nm_hit = 0
            for _ in range(n):
                ep = make()
                ep.setdefault("final_gap", 0)
                if long:
                    ep["sessions"] += [interference_session(P, rng) for _ in range(3)]
                qa = [t for t in ep["qa"] if t[2] is not None][:1]
                if not qa:
                    continue
                q, a, val = qa[0]
                live_episode(w, ep)
                ans = w.generate(q, max_new_tokens=32, update_memory=False)
                hit += int(val.lower() in ans.lower())
                tot += 1
                if not long and name in ("iapp", "babi"):   # can the base model answer without memory?
                    mem.reset_memory()
                    nm_hit += int(val.lower() in w.generate(q, max_new_tokens=32, update_memory=False).lower())
                if len(samples) < 8 and rng.random() < 0.3:
                    samples.append({"suite": name, "long": long, "q": q, "want": val, "got": ans[:80]})
            key = name + ("_long" if long else "")
            out[key] = round(hit / max(1, tot), 3)
            if not long and name in ("iapp", "babi"):
                out[name + "_nomem"] = round(nm_hit / max(1, tot), 3)
    mem.reset_memory()
    out["samples"] = samples
    return out


def score(c: dict) -> float:
    ks = ["copy", "copy_long", "iapp", "iapp_long", "babi", "babi_long", "synth", "synth_long"]
    ks += [k for k in ("personal", "personal_long", "personal", "personal_long") if k in c]  # weighted x2
    ks += [k for k in ("assistant", "assistant_long", "assistant", "assistant_long") if k in c]
    ks += [k for k in ("fusion_inc", "fusion_inc") if k in c]
    ks += [k for k in ("mf_1", "mf_2_3", "mf_2_3", "mf_4_5", "mf_4_5", "mf_6_8", "mf_6_8") if k in c]   # v5e capacity
    ks += [k for k in ("form_paraphrase", "form_cross", "form_indirect") if k in c]   # meaning, not the told sentence
    ks += [k for k in ("mnc_aggregate", "mnc_implicit", "mnc_update") if k in c]   # memory != context
    mem = sum(c[k] for k in ks) / len(ks) - 0.5 * (c.get("iapp_nomem", 0) + c.get("babi_nomem", 0)) / 2 \
        - 0.5 * c.get("fusion_avoid", 0)
    if "chat_end" not in c:
        return mem
    # v4.1: memory AND normal chat must both be good
    keep = min(1.0, c["chat_gen"] / max(0.05, c["chat_gen_base"]))
    return 0.4 * mem + 0.3 * c["chat_end"] + 0.3 * keep - 0.5 * c["chat_leak"]


@torch.no_grad()
def chat_check(w: QwenMemoryWrapper, n: int = 12) -> dict:
    from eval_chat_return import run_chat_return
    r = run_chat_return(w, n=n, seed=31337, modes=("newchat",))["newchat"]
    return {"chat_end": r["end"]["acc"], "chat_mid": r["mid"]["acc"] or 0.0, "chat_gen": r["gen"]["acc"] or 0.0,
            "chat_gen_base": r["gen_base"]["acc"] or 1.0, "chat_leak": r["leak"]["acc"] or 0.0}


# ---------------------------------------------------------------------------- warm start into a WIDER memory
@torch.no_grad()
def load_resized(w: QwenMemoryWrapper, path: str) -> None:
    """Load a checkpoint; memory tensors whose shape grew (e.g. d_mem 256 -> 512) get the old values copied
    into their leading block (new rows of Wk/Wq/Wv small random, new columns of fast_out zero)."""
    sd = torch.load(path, map_location="cpu")
    own = w.model.state_dict()
    fixed = {}
    for k, v in sd.items():
        if k in own and own[k].shape != v.shape and own[k].dim() == v.dim():
            t = own[k].clone().float()
            if "fast_out" in k:
                t.zero_()
            elif k.endswith((".M", ".S")):
                t.zero_()
            sl = tuple(slice(0, min(a, b)) for a, b in zip(t.shape, v.shape))
            t[sl] = v.float()[sl]
            fixed[k] = t.to(own[k].dtype)
            print(f"  resized {k}: {tuple(v.shape)} -> {tuple(t.shape)}", flush=True)
        else:
            fixed[k] = v
    w.model.load_state_dict(fixed, strict=False)


# ---------------------------------------------------------------------------- main
def train_v4(variant: str = "v3_atlas", init_ckpt: str | None = None, out_dir: str = "ckpt", steps: int = 3000,
             eval_every: int = 400, lr: float = 5e-4, data_dir: str = "dataset/generated",
             log_path: str | None = None, commit: Callable[[], None] = lambda: None, lam_rec: float = 0.0,
             tag: str = "", mix_general: float = 0.0, lora_rank: int = 0, lora_lr: float = 1e-4,
             mix_personal: float = 0.0, seed: int = 1, mix_assistant: float = 0.0, mix_fusion: float = 0.0,
             fusion_train: str = "", fusion_test: str = "", check_n: int = 20, chat_n: int = 12,
             fusion_n: int = 12, first_check: bool = True, progress: Callable[[], None] = lambda: None,
             progress_every: int = 250, mix_multifact: float = 0.0, multifact_train: str = "",
             multifact_test: str = "", curriculum: bool = True, accum: int = 1, mix_mnc: float = 0.0,
             mnc_train: str = "", mnc_test: str = "", mnc_n: int = 40) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ProjectConfig(dtype=getattr(torch, os.environ.get("TRAIN_DTYPE", "bfloat16")), **variant_options(variant))   # T4 (Kaggle): float16
    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
    if init_ckpt:
        load_resized(w, init_ckpt)
        print(f"init from {init_ckpt}", flush=True)
    mem, dev = w.memory, cfg.device
    rng = random.Random(seed)
    random.seed(seed)
    P, Pt = Pools("train"), Pools("test")
    V = Vt = None
    FT = []
    if mix_fusion > 0:
        FUSION[:] = load_fusion(fusion_train)
        FT = load_fusion(fusion_test)
        random.Random(5).shuffle(FT)
        print(f"fusion: {len(FUSION)} train / {len(FT)} test conversations", flush=True)
    MFT = []
    if mix_multifact > 0:
        import multifact
        multifact.MULTIFACT[:] = multifact.load_multifact(multifact_train)
        MFT = multifact.load_multifact(multifact_test)
        print(f"multifact: {len(multifact.MULTIFACT)} train / {len(MFT)} test scenarios", flush=True)
    MNCT = []
    if mix_mnc > 0:
        import multifact
        multifact.MNC[:] = multifact.load_mnc(mnc_train)
        MNCT = multifact.load_mnc(mnc_test)[:mnc_n]
        print(f"memory!=context: {len(multifact.MNC)} train / {len(MNCT)} test episodes", flush=True)
    if mix_personal > 0 or mix_assistant > 0:
        from personal_facts import ValuePools
        V, Vt = ValuePools("train"), ValuePools("test")
    lives = [d for d in (LifeDataset.load_json(f) for f in sorted(Path(data_dir).glob("life_*.json")))
             if d.meta.split == "train" and d.sessions and d.probes]
    params = [p for m in getattr(w, "mems", [mem]) for p in m.parameters() if p.requires_grad]
    groups = [{"params": params, "lr": lr}]
    # v11kf (2026-12-01): fact_write pooling params start saturated (pos logit 8.0 -> 99% on token t-1); at lr 1.5e-4
    # Adam moved them by <0.005 in 400 steps (v11k == v9big). FACT_POS_LR / FACT_SCORE_LR give them their own lr.
    _fpl, _fsl = float(os.environ.get("FACT_POS_LR", 0)), float(os.environ.get("FACT_SCORE_LR", 0))
    if _fpl > 0 or _fsl > 0:
        named = [(n_, p_) for m in getattr(w, "mems", [mem]) for n_, p_ in m.named_parameters() if p_.requires_grad]
        pos = [p_ for n_, p_ in named if n_.endswith(("ctx_pos", "val_pos"))] if _fpl > 0 else []
        sco = [p_ for n_, p_ in named if n_.split(".")[0] in ("ctx_score", "val_score")] if _fsl > 0 else []
        special = {id(p_) for p_ in pos + sco}
        groups = [{"params": [p_ for p_ in params if id(p_) not in special], "lr": lr}]
        if pos:
            groups.append({"params": pos, "lr": _fpl, "weight_decay": 0.0})
        if sco:
            groups.append({"params": sco, "lr": _fsl})
        print(f"fact-write lr: {len(pos)} pos params @ {_fpl}, {len(sco)} score params @ {_fsl}", flush=True)
    if lora_rank > 0:
        lora_mods = add_lora_all(w, lora_rank, start_layer=int(os.environ.get("LORA_START", w.hook_layer_idx + 1)))
        lora_params = [p for m in lora_mods for p in (m.A, m.B)]
        groups.append({"params": lora_params, "lr": lora_lr})
        params = params + lora_params
        print(f"LoRA r={lora_rank} on {len(lora_mods)} linears (layers {w.hook_layer_idx + 1}+)", flush=True)
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    name = f"{variant.replace('v3', 'v4')}{tag}"
    log: dict = {"variant": name, "init": init_ckpt, "steps": [], "checks": []}
    bank = build_gen_bank(w, P) if mix_general > 0 else []
    best = float("-inf")   # first_check=False: no step-0 eval, the first check always saves a checkpoint
    if first_check:
        w.model.eval()
        c0 = heldout_check(w, Pt, n=check_n, V=Vt, assistant=mix_assistant > 0)
        if mix_general > 0:
            c0.update(chat_check(w, n=chat_n))
        if FT:
            c0.update(fusion_check(w, FT, n=fusion_n))
        if MFT:
            from multifact import capacity_check
            c0.update(capacity_check(w, MFT, n_per_bucket=fusion_n))
        c0["step"] = 0
        c0["score"] = round(score(c0), 4)
        log["checks"].append(c0)
        print("CHECK", json.dumps({k: v for k, v in c0.items() if k != "samples"}), flush=True)
        best = c0["score"]
    run = {"loss": 0.0, "read": 0.0, "rec": 0.0, "n": 0}
    t0 = time.time()
    for step in range(1, steps + 1):
        w.model.train()
        if MFT:
            import multifact
            multifact.CAP["n"] = multifact.curriculum_cap(step, steps) if curriculum else 8
        FACT_SPARSE_RAMP["f"] = min(1.0, max(0.0, (step / steps - 0.3) / 0.3))
        # gradient accumulation: `accum` episodes per optimizer step (effective batch = accum; steadier updates)
        opt.zero_grad()
        loss_acc, info, n_ok = 0.0, {}, 0
        for _a in range(accum):
            ep = sample_episode(P, lives, rng, mix_personal, V, mix_assistant, mix_fusion, mix_multifact, mix_mnc)
            if bank and "fusion" not in ep:
                if rng.random() < mix_general:      # general-heavy: memory is loaded, the user talks about other things
                    ep["general"] = [("__GEN__",) + tuple(rng.choice(bank)) for _ in range(2)]
                    if rng.random() < 0.5 and not ep.get("multifact"):   # multifact: every fact is always asked
                        ep["qa"] = []
                elif rng.random() < 0.5:            # ask the memory, THEN something else (state carries on)
                    ep["general"] = [("__GEN__",) + tuple(rng.choice(bank))]
                    ep["sequential"] = rng.random() < 0.5
            try:
                loss, info_a = run_multi(w, ep, dev, lam_rec=lam_rec)
                (loss / accum).backward()
                loss_acc += float(loss)
                for k_, v_ in info_a.items():
                    if isinstance(v_, (int, float)):
                        info[k_] = info.get(k_, 0.0) + float(v_)
                n_ok += 1
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print("OOM skip episode", flush=True)
            mem._grad_state = None
        if n_ok == 0:
            opt.zero_grad()
            continue
        info = {k_: v_ / n_ok for k_, v_ in info.items()}
        loss = torch.tensor(loss_acc / n_ok)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        mem._grad_state = None
        run["loss"] += float(loss); run["read"] += info.get("read", 0.0); run["rec"] += info.get("rec", 0.0); run["n"] += 1
        if step % 25 == 0:
            n = run["n"]
            row = {"step": step, "loss": round(run["loss"] / n, 4), "read": round(run["read"] / n, 4),
                   "rec": round(run["rec"] / n, 4),
                   "g_gen": round(info.get("g_gen", 0), 4), "jepa": round(info.get("jepa", 0), 4),
                   "sec": round(time.time() - t0)}
            if CTX_HID > 0:
                row["hid"] = round(info.get("hid", 0), 4)
            if CTX_ISO > 0:
                row["iso"] = round(info.get("iso", 0), 4)
            if CTX_KALIGN > 0:
                row["kal"] = round(info.get("kal", 0), 4)
            if PF_LOSS:
                for k_ in ("pf_told", "pf_never"):
                    if k_ in info:
                        row[k_] = round(info[k_], 3)
            if CTX_NEVER > 0 and CTX_KD == 0:
                row["never_sft"] = round(info.get("never_sft", 0), 4)
            if CTX_KD > 0:
                row["kd"] = round(info.get("kd", 0), 4)
                row["kd_used"] = round(CTX_KD_STATS["used"] / max(1, CTX_KD_STATS["tried"]), 3)
                if CTX_ONPOLICY > 0:
                    row["kd_on"] = round(info.get("kd_on", 0), 4)
                if CTX_NEVER > 0:
                    row["never_used"] = round(CTX_KD_STATS["never_used"] / max(1, CTX_KD_STATS["never_tried"]), 3)
            if getattr(mem, "fact_write", False):   # how much of the write key still comes from token t-1 only
                row["ctx_last"] = round(float(torch.softmax(mem.ctx_pos.detach().float(), 0)[-1]), 4)
                row["val_last"] = round(float(torch.softmax(mem.val_pos.detach().float(), 0)[-1]), 4)
            log["steps"].append(row)
            print(json.dumps(row), flush=True)
            run = {"loss": 0.0, "read": 0.0, "rec": 0.0, "n": 0}
        if step % progress_every == 0 and step % eval_every and log_path:   # cheap: log only, no eval
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
            progress()
        if step % eval_every == 0 or step == steps:
            w.model.eval()
            c = heldout_check(w, Pt, n=check_n, V=Vt, assistant=mix_assistant > 0)
            if mix_general > 0:
                c.update(chat_check(w, n=chat_n))
            if FT:
                c.update(fusion_check(w, FT, n=fusion_n))
            if MFT:
                from multifact import capacity_check
                c.update(capacity_check(w, MFT, n_per_bucket=fusion_n))
            if MNCT:
                from eval_mnc import run_mnc
                sm, _ = run_mnc(w, MNCT, "memory", log=None)
                c.update({f"mnc_{k}": v for k, v in sm.items() if k != "n"})
            c["step"] = step
            c["score"] = round(score(c), 4)
            log["checks"].append(c)
            print("CHECK", json.dumps({k: v for k, v in c.items() if k not in ("samples", "mf_samples")}), flush=True)
            mem.reset_memory()
            save_model(w, out / f"unified_nested_L18_{name}_last.pt")   # always keep the latest state (failures are diagnosed, not discarded)
            if c["score"] > best:
                best = c["score"]
                save_model(w, out / f"unified_nested_L18_{name}_blank.pt")
                print(f"  new best {best:.3f}", flush=True)
            if log_path:
                Path(log_path).parent.mkdir(parents=True, exist_ok=True)
                Path(log_path).write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
            commit()
    log["best"] = best
    return log


if __name__ == "__main__":
    import sys
    v = sys.argv[1] if len(sys.argv) > 1 else "v3_atlas"
    train_v4(v, init_ckpt=sys.argv[2] if len(sys.argv) > 2 else None, out_dir="/content/ckpt",
             steps=int(sys.argv[3]) if len(sys.argv) > 3 else 3000, log_path=f"/content/train_log_{v}_v4.json")
    open("/content/JOB_DONE", "w").write("ok")
