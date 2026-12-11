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
        w.model(input_ids=ids, logits_to_keep=1, use_cache=False)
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
NEVER_W = float(os.environ.get("NEVER_W", 1.0))        # v21 (a3 fix): weight of a never-told QA item in the episode mean
PREF_TWIN = float(os.environ.get("PREF_TWIN", 0.0))      # a19/v29: prob. of adding twin preference pairs per multifact episode
PREF_BETA = float(os.environ.get("PREF_BETA", 2.0))      # SimPO-style reference-free preference loss
PREF_GAMMA = float(os.environ.get("PREF_GAMMA", 0.5))
PREF_W = float(os.environ.get("PREF_W", 1.0))
PREF_K = int(os.environ.get("PREF_K", 3))          # f1: score only the first K answer tokens (the decision tokens)
PREF_STATS = {"told": [], "never": []}   # running margins since the last progress row
# v30 (2026-12-04, plan p2 + Fable f3): restate-then-decide + gradient routing. All default OFF.
RESTATE = os.environ.get("RESTATE", "0") == "1"          # never target = the question's answer frame + refusal tail
ROUTE_REF = os.environ.get("ROUTE_REF", "0") == "1"      # refusal CE + p_found losses update ONLY the refusal path params
TWIN_NEVER = float(os.environ.get("TWIN_NEVER", 0.0))    # prob. per multifact episode of a value-removed twin never item
PF_VSLOT = os.environ.get("PF_VSLOT", "0") == "1"        # p_found loss / unlikelihood at the value slot, not the first token
REF_TAIL_TH, REF_TAIL_EN = "… คุณยังไม่ได้บอกผมครับ", "… you haven't told me that."
TWIN_STATS: dict = {}
M_HANDOFF_P = float(os.environ.get("M_HANDOFF_P", "0.0"))       # v2: prob on multi-session train ep of extra fade on M to force Loop-2 handoff
M_HANDOFF_DAYS = float(os.environ.get("M_HANDOFF_DAYS", "45.0")) # v2: exp(-0.05 * 45) = 0.105 on M & G_fam, leaving V=1.0 intact
ROUTE_TWIN_ALL = os.environ.get("ROUTE_TWIN_ALL", "0") == "1"   # v30e (Fable f4): twin refusal CE -> ALL params (minimal pairs)
ROUTE_TAIL_ALL = os.environ.get("ROUTE_TAIL_ALL", "0") == "1"   # v30e: refusal-tail tokens after the first -> all params (format)
TWIN_N = int(os.environ.get("TWIN_N", "1"))                     # v30e: value-removed twin items per episode


def restate_target(answer: str, value: str, th: bool):
    """(target, frame) with the answer's own frame before the value, then a refusal tail; None if the value is not in it."""
    if not answer or not value:
        return None
    i = answer.find(value)
    if i <= 0:
        return None
    frame = answer[:i].rstrip()
    return frame + " " + (REF_TAIL_TH if th else REF_TAIL_EN), frame


def frame_k(tok, frame: str, target: str) -> int:
    """number of answer tokens shared by the frame and the full target (Thai can merge across the boundary)."""
    a, b = tok(frame, add_special_tokens=False).input_ids, tok(target, add_special_tokens=False).input_ids
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k
NEVER_HINGE_OFF = os.environ.get("NEVER_HINGE_OFF", "0") == "1"   # v21 (a3 fix): no "g_read must open" hinge on never items, any mode
SLOT_POS = float(os.environ.get("SLOT_POS", 0.0))        # v25 (Carbon a16, M+ co-trained retriever): told query -> the written slot that decodes its value
SLOT_POS_TAU = float(os.environ.get("SLOT_POS_TAU", 0.12))
SLOT_NEG_M = float(os.environ.get("SLOT_NEG_M", 0.15))     # a15: margin below SLOT_TAU
NEG_KAL_WIDE = os.environ.get("NEG_KAL_WIDE", "0") == "1"  # a15: NEG_KAL window covers the question words (off = v22 behaviour)
SLOT_NEG = float(os.environ.get("SLOT_NEG", 0.0))        # v24 (Carbon a14): never-told query must not match any WRITTEN slot key (cos <= .25)
JEPA_CTR = os.environ.get("JEPA_CTR", "0") == "1"       # v24 (problem 6): centered + episode-contrastive JEPA (InfoNCE vs other told values)
JEPA_TAU = float(os.environ.get("JEPA_TAU", 0.15))
_TGT_CACHE: dict = {}
_TGT_MEAN: dict = {}
YMED_READ = float(os.environ.get("YMED_READ", 0.0))      # v23 (Carbon a8): CE of lm_head(y_med) on the answer tokens
SLOTK_ORTHO = float(os.environ.get("SLOTK_ORTHO", 0.0))  # v23: within-expert slot-key orthogonality
NEG_KAL = float(os.environ.get("NEG_KAL", 0.0))          # v22 (Carbon a6): never-question queries pushed away from all episode keys (cos <= .25)
UL_FULL = os.environ.get("UL_FULL", "0") == "1"          # v22: unlikelihood of told values over the whole refusal, not only p0
NEARMISS_Q_P = float(os.environ.get("NEARMISS_Q_P", 0.0))  # v22: near-miss QUESTION with a plain refusal target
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
                  val: str | None = None, ctx: str | None = None, never: bool = False, iso: str | None = None, kal=None, told_vals=(), near_val: str | None = None,
                  jepa_negs=(), vk: int | None = None, route_all: bool = False):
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
    out_m = w.model(input_ids=ids, labels=lbl, output_hidden_states=bool(use_hid or use_iso), use_cache=False)
    g_r = [m.last_gate for m in mems]
    g_w = [m.last_write_gate for m in mems]
    ys = [m.last_y_fast for m in mems]
    yms = [getattr(m, "last_y_med", None) for m in mems]
    sqns = [getattr(m, "last_slot_qn", None) for m in mems]   # a15: capture now — the general-prompt forward below overwrites it
    xq_saved = mems[0].last_x_in                 # v18: L18 inputs of THIS forward (later forwards overwrite last_x_in)
    pfs = [getattr(m, "last_p_found", None) for m in mems]
    route = torch.tensor(0.0, device=dev)    # v30: losses that may only update the refusal path (ROUTE_REF)
    vslot = None                             # v30: position whose output predicts the first value / refusal-tail token
    if vk is not None and vk > 0 and (lbl != -100).any():   # d1: vk=0 would silently decide at the first token again
        vslot = int((lbl[0] != -100).nonzero()[0]) + vk - 1
    lm_term = out_m.loss
    if never and RESTATE and vslot is not None and vslot + 1 < ids.shape[1]:
        ce_ref = F.cross_entropy(out_m.logits[0, vslot:-1].float(), ids[0, vslot + 1:])   # f3: frame tokens weight 0
        if ROUTE_REF and not route_all:
            if ROUTE_TAIL_ALL and vslot + 2 < ids.shape[1]:   # v30e: decision token routed, the rest of the tail is format
                ce_dec = F.cross_entropy(out_m.logits[0, vslot:vslot + 1].float(), ids[0, vslot + 1:vslot + 2])
                ce_tail = F.cross_entropy(out_m.logits[0, vslot + 1:-1].float(), ids[0, vslot + 2:])
                route = route + ce_dec
                lm_term = ce_tail
            else:
                route = route + ce_ref
                lm_term = torch.zeros((), device=dev)
        else:   # no routing, or a minimal-pair twin (v30e ROUTE_TWIN_ALL): the whole refusal trains every parameter
            lm_term = ce_ref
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
        if YMED_READ > 0:
            ymr = [F.cross_entropy(_lm_decode(w, y[:, :-1][msk]), tgt[msk]) for y in yms if y is not None and y.shape[1] == ids.shape[1]]
            if ymr:
                read = read + YMED_READ * sum(ymr) / len(ymr)
    gen_q = random.choice(["เมืองหลวงของประเทศไทยคือที่ไหน", "น้ำเดือดที่อุณหภูมิกี่องศาเซลเซียส",
                           "ดวงอาทิตย์ขึ้นทางทิศใด", "ภาษาไพทอนนิยมใช้ในงานด้านใด"] + GENERAL_TEXTS_TH)
    gen_in = tok(_chat(tok, gen_q), return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    out_g = w.model(input_ids=gen_in, use_cache=False).logits
    g_rg = [m.last_gate for m in mems]
    g_wg = [m.last_write_gate for m in mems]
    with torch.no_grad(), original_qwen(w):
        ref = w.model(input_ids=gen_in, use_cache=False).logits
    kl = F.kl_div(F.log_softmax(out_g.float(), -1), F.log_softmax(ref.float(), -1), log_target=True, reduction="batchmean")
    gate = 0.0
    for gr, gw, grg, gwg in zip(g_r, g_w, g_rg, g_wg):
        hinge = 0.0 if (never and (NEVER_HINGE_OFF or os.environ.get("MEM_ABSTAIN", "") == "gate")) else (0.85 - gr.max()).clamp(min=0.0)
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
        a0_ = int((lbl[0] != -100).nonzero()[0]); p0 = a0_ - 1
        ans_ = ids[0, a0_:].tolist()
        def _vpos(v):   # position whose output predicts the first token of value v inside the answer (or None)
            if not v:
                return None
            vt_ = set(tok(v, add_special_tokens=False).input_ids[:1] + tok(" " + v, add_special_tokens=False).input_ids[:1])
            j = next((j for j in range(len(ans_)) if ans_[j] in vt_), None)
            return None if j is None else a0_ + j - 1
        pf_l0 = [pf[0, :, 0] for pf in pfs if pf is not None and pf.shape[1] == ids.shape[1]]
        if pf_l0:
            P = torch.stack(pf_l0).clamp(1e-4, 1 - 1e-4)                    # (n_layers_with_pf, T)
            if PF_VSLOT and vslot is not None:   # v30: decide where the read query is statement-shaped
                if never:
                    pf_l = 0.5 * -torch.log1p(-P[:, vslot]).mean()
                    pf_info["pf_never"] = float(P[:, vslot].mean()); pf_info["pf_never_fork"] = float(P[:, vslot].max())
                    pf_info["_pf_n"] = P[:, vslot].mean()
                else:
                    pf_l = 0.3 * -torch.log(P[:, vslot]).mean()
                    pf_info["pf_told"] = float(P[:, vslot].mean()); pf_info["pf_told_vpos"] = float(P[:, vslot].mean())
                    pf_info["_pf_t"] = P[:, vslot].mean()
            elif never:   # v20b (Bug 1): the refusal/answer fork is AFTER the shared first token ("คุณ"/"You") -> cover p0..p0+3
                hi_ = min(ids.shape[1] - 1, p0 + (3 if near_val else 4))
                pf_l = 0.5 * -torch.log1p(-P[:, p0:hi_]).mean()
                pf_info["pf_never"] = float(P[:, p0].mean()); pf_info["pf_never_fork"] = float(P[:, p0:hi_].max())
                yp = _vpos(near_val)                                           # v21 two-clause: "...but you told me Y"
                if yp is not None and yp > hi_:
                    pf_l = pf_l + 0.3 * -torch.log(P[:, yp]).mean()
            else:       # told: found at the start AND where the value is decoded
                pos_ = [p0] + ([_vpos(val)] if _vpos(val) is not None else [])
                pf_l = 0.3 * -torch.log(P[:, pos_]).mean()
                pf_info["pf_told"] = float(P[:, p0].mean())
                if len(pos_) > 1:
                    pf_info["pf_told_vpos"] = float(P[:, pos_[1]].mean())
        if never and told_vals:      # unlikelihood: a refusal must not start with a value that WAS told
            st_ul = vslot if (PF_VSLOT and vslot is not None) else p0
            hi_ul = (ids.shape[1] - 1) if (UL_FULL and not near_val) else (st_ul + 1)
            lp0 = F.log_softmax(out_m.logits[0, st_ul:hi_ul].float(), -1)   # do not START (UL_FULL: nor say anywhere) a told value
            ul_l = torch.zeros((), device=dev)
            for v in told_vals:
                vid = tok(v, add_special_tokens=False).input_ids[:1] + tok(" " + v, add_special_tokens=False).input_ids[:1]
                if vid:
                    pvv = lp0.exp()[:, vid].sum(-1).clamp(max=0.999)
                    ul_l = ul_l - 0.5 * torch.log1p(-pvv).mean()
            if ROUTE_REF and route_all:   # f5: on minimal-pair twins the anti-leak term is a decision signal -> all params
                lm_term = lm_term + ul_l
            else:
                pf_l = pf_l + ul_l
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
    if NEG_KAL > 0 and kal is not None and never and not near_val and (lbl != -100).any() and xq_saved is not None:
        X_w, _ = kal
        p0n = int((lbl[0] != -100).nonzero()[0]) - 1
        m0 = mems[0]
        qn = F.normalize(m0._feat(xq_saved[0, max(3, p0n - (16 if NEG_KAL_WIDE else 8)):p0n + 1], query=True).float(), dim=-1)   # a15: include question words
        Kn = F.normalize(m0._feat(X_w, query=False).float(), dim=-1)
        kal_l = kal_l + NEG_KAL * F.relu((qn @ Kn.T).max(-1).values - 0.25).pow(2).mean()
    ortho_l = torch.tensor(0.0, device=dev)
    if SLOT_POS > 0 and val and not never and (lbl != -100).any():
        p0p = int((lbl[0] != -100).nonzero()[0]) - 1
        vid = list(dict.fromkeys(tok(val, add_special_tokens=False).input_ids[:1] + tok(" " + val, add_special_tokens=False).input_ids[:1]))
        for m, qn_ in zip(mems, sqns):
            st_ = getattr(m, "_grad_state", None)
            if qn_ is None or st_ is None or qn_.shape[1] != ids.shape[1] or not vid:
                continue
            Vw = st_[2] if st_[2].dim() == 3 else st_[2][0]
            has_v = Vw.detach().norm(dim=-1) > 1e-6
            if int(has_v.sum()) < 2:
                continue
            with torch.no_grad():   # positive = the written slot whose value decodes the answer's first token best
                Vv = Vw.detach()[has_v]
                if getattr(m, "slot_val_dim", m.d_model) < m.d_model:
                    Vv = m.slot_val_up(Vv)
                lp = F.log_softmax(_lm_decode(w, Vv), -1)[:, vid].max(-1).values
            pos = int(lp.argmax())
            Kw = m._slot_kn()[has_v]
            lg = (qn_[0, p0p] @ Kw.T) / SLOT_POS_TAU
            ortho_l = ortho_l + SLOT_POS * F.cross_entropy(lg[None], torch.tensor([pos], device=lg.device)) / len(mems)
    if SLOT_NEG > 0 and never and not near_val and (lbl != -100).any():
        p0s = int((lbl[0] != -100).nonzero()[0]) - 1
        for m, qn_ in zip(mems, sqns):
            st_ = getattr(m, "_grad_state", None)
            if qn_ is None or st_ is None or qn_.shape[1] != ids.shape[1]:
                continue
            Vw = st_[2] if st_[2].dim() == 3 else st_[2][0]
            has_v = Vw.detach().norm(dim=-1) > 1e-6                       # (E, Sn) written slots of THIS episode
            if not has_v.any():
                continue
            Kw = m._slot_kn()[has_v]                                       # (n_written, D)
            qq = qn_[0, max(3, p0s - 16):p0s + 1]                          # a15: question words + closing template .. answer start
            ortho_l = ortho_l + SLOT_NEG * F.relu((qq @ Kw.T).max(-1).values - SLOT_NEG_M).pow(2).mean() / len(mems)
    if SLOTK_ORTHO > 0:   # a9: added to total directly (not via CTX_KALIGN)
        for m in mems:
            Kn = m._slot_kn() if hasattr(m, "_slot_kn") else F.normalize(m.slot_keys, dim=-1)   # a15: keys actually used for addressing
            ortho_l = ortho_l + SLOTK_ORTHO * (Kn @ Kn.transpose(-1, -2) - torch.eye(Kn.shape[1], device=Kn.device)).pow(2).mean() / len(mems)
    if ROUTE_REF:   # v30: p_found / unlikelihood terms train the refusal path only
        route = route + pf_l
        pf_add = torch.zeros((), device=dev)
    else:
        pf_add = pf_l
    total = ortho_l + lm_term + lam_read * read + 0.5 * kl + 0.8 * gate + CTX_KD * kd + CTX_ONPOLICY * kd_on + CTX_HID * hid + CTX_ISO * iso_l + CTX_KALIGN * kal_l + pf_add
    jepa = torch.tensor(0.0, device=dev)
    if LAM_JEPA > 0 and val and (lbl != -100).any():
        p = int((lbl[0] != -100).nonzero()[0]) - 1          # position whose output predicts the first answer token
        n = 0
        if JEPA_CTR:   # targets are frozen-Qwen states -> cache; centre by a running mean so the shared cone (.8 cos) is removed
            def _tg(v_):
                if v_ not in _TGT_CACHE:
                    _TGT_CACHE[v_] = [t_.detach() for t_ in _value_targets(w, v_, dev)]
                return _TGT_CACHE[v_]
            negs = [v_ for v_ in dict.fromkeys(jepa_negs) if v_ and v_.lower() != val.lower()][:7]
            T_all = [_tg(val)] + [_tg(v_) for v_ in negs]
            for li, y in enumerate(ys):
                if y is None or p < 0:
                    continue
                Tl = torch.stack([t_[li] for t_ in T_all])                       # (1+K, D)
                if Tl.shape[0] >= 2:   # a15: only multi-value episodes update the mean (1-value cold start would zero the target)
                    mu = _TGT_MEAN.get(li)
                    _TGT_MEAN[li] = (Tl.mean(0) if mu is None else 0.99 * mu + 0.01 * Tl.mean(0)).detach()
                if li not in _TGT_MEAN:
                    continue
                Tc = F.normalize(Tl - _TGT_MEAN[li], dim=-1)
                yc = F.normalize(y[0, p].float(), dim=-1)
                if Tc.shape[0] > 1:
                    jepa = jepa + F.cross_entropy((Tc @ yc / JEPA_TAU)[None], torch.zeros(1, dtype=torch.long, device=Tc.device))
                else:
                    jepa = jepa + 1.0 - (Tc[0] * yc).sum()
                n += 1
        else:
          tgts = _value_targets(w, val, dev)
          for y, t in zip(ys, tgts):
            if y is not None and p >= 0:
                jepa = jepa + 1.0 - torch.nn.functional.cosine_similarity(y[0, p].float(), t, dim=0)
                n += 1
        jepa = jepa / max(1, n)
        total = total + LAM_JEPA * jepa
    if think:
        total = total + 0.5 * close_think_ce(out_g, gen_in)
    return total, {"lm": float(out_m.loss), "read": float(read), "kl": float(kl), "g_read": float(g_r[0].mean()),
                   "g_gen": float(sum(g.mean() for g in g_rg) / len(mems)), "jepa": float(jepa), "kd": float(kd), "kd_on": float(kd_on), "hid": float(hid), "iso": float(iso_l), "kal": float(kal_l), "pf": float(pf_l), "_route": route, **pf_info}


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



def _pref_score(w, mems, state, q: str, a: str, dev: str):
    """a19/v29: mean log-prob of answer a (answer tokens incl. <|im_end|>) given q and the memory state `state`."""
    from train import encode_qa
    st, sg = state
    for m, t, g in zip(mems, st, sg):
        m.__dict__["_grad_state"] = tuple(x.clone() for x in t) if t is not None else None
        m.__dict__["_gfam_grad"] = g
    w.bypass_memory = False
    ids, lbl = encode_qa(w.tokenizer, q, a, dev)
    logits = w.model(input_ids=ids).logits[0, :-1].float()
    tgt = lbl[0, 1:]
    pos = (tgt != -100).nonzero()[:, 0][:max(1, PREF_K)]          # f1: decision tokens only (refusal is fixed after token 1)
    lp = torch.log_softmax(logits[pos], -1).gather(-1, tgt[pos][:, None])[:, 0]
    return lp.mean()


def _pref_pair(w, mems, state, q, chosen, rejected, dev):
    import torch.nn.functional as F
    d = _pref_score(w, mems, state, q, chosen, dev) - _pref_score(w, mems, state, q, rejected, dev)
    return -F.logsigmoid(PREF_BETA * d - PREF_GAMMA), float(d)


def pref_twin_loss(w, ep: dict, mems, saved, saved_g, dev: str):
    """a19/v29 twin preference pairs (Cheng et al. 2024 / Divide-Then-Align, reference-free SimPO loss).
    told twin : full memory, told q   -> chosen gold answer  > rejected refusal
    never twin: memory rebuilt WITHOUT the messages carrying v, same q -> chosen refusal > rejected answer leaking another told value.
    The only difference between the two contexts is the memory content, so the decision must come from memory."""
    qa = [it for it in ep["qa"] if len(it) > 2 and it[2]]
    if not qa:
        return None, {}
    q, a, v = random.choice(qa)
    th = any("\u0e00" <= ch <= "\u0e7f" for ch in q)
    refusal = random.choice(REFUSAL_TH if th else REFUSAL_EN)
    info, losses = {}, []
    l_t, d_t = _pref_pair(w, mems, (saved, saved_g), q, a, refusal, dev)
    with torch.no_grad():   # f1: anchor log — SimPO can widen the margin by lowering both scores
        PREF_STATS.setdefault("chosen_told", []).append(float(_pref_score(w, mems, (saved, saved_g), q, a, dev)))
    losses.append(l_t); info["pref_told_margin"] = d_t; PREF_STATS["told"].append(d_t)
    vl = v.lower()
    sess = [dict(s_, msgs=[m for m in s_["msgs"] if vl not in m.lower()]) for s_ in ep["sessions"]]
    others = [o for _, _, o in qa if o and o.lower() != vl and vl not in o.lower() and o.lower() not in vl]
    if v in a and sum(len(s_["msgs"]) for s_ in sess) > 0:   # f1: only literal-value answers (paraphrase rej==a was label noise)
        for m in mems:   # f1: NOT reset_memory() (in-place zero_ of buffers saved for backward); buffers are still zero
            for k_ in ("_grad_state", "_gfam_grad", "_pending", "_conf_peak", "_sc_cache"):
                m.__dict__[k_] = None
        for i, s_ in enumerate(sess):
            if i > 0:
                _fade(w, s_["gap"])
            write_messages_rec(w, s_["msgs"], dev, None)
            w.memory.consolidate()
        _fade(w, ep["final_gap"] + float(ep.get("_handoff_days", 0.0)))
        st2 = [tuple(t.detach() for t in m._grad_state) if m._grad_state is not None else None for m in mems]   # f1: no grad into writes
        sg2 = [m.__dict__.get("_gfam_grad").detach() if m.__dict__.get("_gfam_grad") is not None else None for m in mems]
        rej = a.replace(v, random.choice(others)) if (others and v in a) else a
        l_n, d_n = _pref_pair(w, mems, (st2, sg2), q, refusal, rej, dev)
        losses.append(l_n); info["pref_never_margin"] = d_n; PREF_STATS["never"].append(d_n)
    info["pref_n"] = len(losses)
    return sum(losses) / len(losses), info



def twin_state(w, ep: dict, mems, v: str, dev: str):
    """Rebuild the memory from the episode WITHOUT every message containing v; return the DETACHED state (Fable f1/f3):
    no reset_memory() (in-place zero_ of buffers saved for backward), no no_grad rebuild (in-place buffer writes)."""
    vl = v.lower()
    if not any(vl in m.lower() for s_ in ep["sessions"] for m in s_["msgs"]):   # d1: paraphrased telling -> cannot remove it
        TWIN_STATS["skip_paraphrase"] = TWIN_STATS.get("skip_paraphrase", 0) + 1
        return None
    sess = [dict(s_, msgs=[m for m in s_["msgs"] if vl not in m.lower()]) for s_ in ep["sessions"]]
    if sum(len(s_["msgs"]) for s_ in sess) == 0:
        return None
    TWIN_STATS["built"] = TWIN_STATS.get("built", 0) + 1
    for m in mems:
        for k_ in ("_grad_state", "_gfam_grad", "_pending", "_conf_peak", "_sc_cache"):
            m.__dict__[k_] = None
    for i, s_ in enumerate(sess):
        if i > 0:
            _fade(w, s_["gap"])
        write_messages_rec(w, s_["msgs"], dev, None)
        w.memory.consolidate()
    _fade(w, ep["final_gap"] + float(ep.get("_handoff_days", 0.0)))
    st = [tuple(t.detach() for t in m._grad_state) if m._grad_state is not None else None for m in mems]
    sg = [m.__dict__.get("_gfam_grad").detach() if m.__dict__.get("_gfam_grad") is not None else None for m in mems]
    return st, sg


def twin_never_item(w, ep: dict, mems, vals: list, dev: str, used: set | None = None):
    """v30: same told question, memory without the fact -> target = the question's own frame + refusal tail."""
    cand = [it for it in ep["qa"] if len(it) > 2 and it[2] and it[1].find(it[2]) > 0 and it[2] not in (used or set())]
    if not cand:
        return None
    q, a, v = random.choice(cand)
    if used is not None:
        used.add(v)
    rt = restate_target(a, v, any("\u0e00" <= ch <= "\u0e7f" for ch in q))
    ts = twin_state(w, ep, mems, v, dev) if rt else None
    if ts is None:
        return None
    for m, st_, sg_ in zip(mems, ts[0], ts[1]):
        m.__dict__["_grad_state"] = tuple(t.clone() for t in st_) if st_ is not None else None
        m.__dict__["_gfam_grad"] = sg_
    others = [x for x in vals if x and x.lower() != v.lower()]
    l, qi = qa_loss_multi(w, q, rt[0], dev, lam_read=0.0, never=True, told_vals=others if PF_LOSS else (),
                          vk=frame_k(w.tokenizer, rt[1], rt[0]), route_all=ROUTE_TWIN_ALL)
    return (l, qi) if l is not None else None

def run_multi(w: QwenMemoryWrapper, ep: dict, dev: str, lam_rec: float = 0.0):
    if "fusion" in ep:
        return run_fusion(w, ep, dev)
    mems = getattr(w, "mems", [w.memory])
    w.memory.reset_memory()
    wl, recs = [], ([] if (lam_rec > 0 or (CTX_KALIGN > 0 and ep.get("multifact"))) else None)
    _tbtt = int(os.environ.get("TBTT_SESS", "0"))
    _nsess = len(ep["sessions"])
    for i, s in enumerate(ep["sessions"]):
        if _tbtt > 0 and (_nsess - i) > _tbtt:
            if i > 0 and s["gap"] > 0:
                w.memory.forget(s["gap"])
            with torch.no_grad():
                write_messages_rec(w, s["msgs"], dev, None)
                w.memory.consolidate()
        else:
            if i > 0:
                if _tbtt > 0 and (_nsess - i) == _tbtt and s["gap"] > 0:
                    w.memory.forget(s["gap"])
                else:
                    _fade(w, s["gap"])
            wl += write_messages_rec(w, s["msgs"], dev, recs)
            w.memory.consolidate()
    _hdays = M_HANDOFF_DAYS if (M_HANDOFF_P > 0 and len(ep["sessions"]) >= 2 and random.random() < M_HANDOFF_P) else 0.0
    ep["_handoff_days"] = _hdays
    _fade(w, ep["final_gap"] + _hdays)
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
    _qmax = int(os.environ.get("QA_MAX_ITEMS", 0))   # v32: long episodes -> train on a random subset of the told QA
    if _qmax and len(items) > _qmax:
        items = random.sample(items, _qmax)
    if CTX_NEVER > 0 and ep.get("multifact") and random.random() < CTX_NEVER:
        import multifact as _mf
        told = {f.lower() for _, _, f in ep["qa"] if f}
        pool = [f for sc in random.sample(_mf.MULTIFACT, min(20, len(_mf.MULTIFACT))) for f in sc["facts"]
                if f["value"].lower() not in told]
        if ep.get("never_told") and random.random() < NEARMISS_P:
            pool = []
            items.append(("__NEVER__",) + tuple(random.choice(ep["never_told"])))
        elif ep.get("never_told") and random.random() < NEARMISS_Q_P:
            pool = []
            items.append(("__NEVER__", random.choice(ep["never_told"])[0]))
        if pool:
            f = random.choice(pool)
            if HARD_NEG > 0 and random.random() < HARD_NEG:   # hard negative: most word overlap with a told question
                tq = [set(q.lower().split()) for q, _, _ in ep["qa"]]
                f = max(pool, key=lambda g: max((len(set(g["question"].lower().split()) & t) for t in tq), default=0))
            rt = restate_target(f.get("answer", ""), f.get("value", ""), any("\u0e00" <= ch <= "\u0e7f" for ch in f["question"])) if RESTATE else None
            if rt:   # v30: ("__NEVER__", q, frame+tail, near_val=None, vk)
                items.append(("__NEVER__", f["question"], rt[0], None, frame_k(w.tokenizer, rt[1], rt[0])))
            else:
                items.append(("__NEVER__", f["question"]))
    sequential = ep.get("sequential", False)   # real chat: the state carries on after each question
    route_sum = torch.tensor(0.0, device=dev)
    pf_t_list, pf_n_list = [], []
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
                                  never=(PF_LOSS or len(item) > 4), told_vals=vals if PF_LOSS else (), near_val=item[3] if len(item) > 3 else None,
                                  kal=kal if NEG_KAL > 0 else None, vk=item[4] if len(item) > 4 else None)
            if l is None:
                continue
            info["never_sft"] = float(l)
            l = l * NEVER_W
            route_sum = route_sum + NEVER_W * qi.pop("_route", 0.0)
            _pfn = qi.pop("_pf_n", None)
            if torch.is_tensor(_pfn):
                pf_n_list.append(_pfn)
            for k_ in ("pf_never", "pf_never_fork"):
                if k_ in qi:
                    info[k_] = qi[k_]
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
                                  kal=kal if (len(item) > 2 and item[2]) else None,
                                  jepa_negs=vals if JEPA_CTR else (),
                                  vk=(frame_k(w.tokenizer, item[1][:item[1].find(item[2])].rstrip(), item[1])
                                      if (PF_VSLOT and len(item) > 2 and item[2] and item[1].find(item[2]) > 0) else None))
            route_sum = route_sum + qi.pop("_route", 0.0)
            _pft = qi.pop("_pf_t", None)
            if torch.is_tensor(_pft):
                pf_t_list.append(_pft)
            info.update(qi)
        qa_sum = qa_sum + l
    n_items = len(items)
    if TWIN_NEVER > 0 and RESTATE and ep.get("multifact") and not sequential and random.random() < TWIN_NEVER:
        used: set = set()
        for _t in range(max(1, TWIN_N)):   # v30e: several minimal pairs per episode (answer:refuse ~2:1 at the value slot)
            tw = twin_never_item(w, ep, mems, vals, dev, used)   # last: it rebuilds the memory state (detached)
            if tw is None:
                break
            l_tw, qi_tw = tw
            qa_sum = qa_sum + NEVER_W * l_tw
            route_sum = route_sum + NEVER_W * qi_tw.pop("_route", 0.0)
            _pfn2 = qi_tw.pop("_pf_n", None)
            if torch.is_tensor(_pfn2):
                pf_n_list.append(_pfn2)
            n_items += 1
            info["twin_sft"] = float(l_tw)
            for k_ in ("pf_never",):
                if k_ in qi_tw:
                    info["pf_twin"] = qi_tw[k_]
    _pf_m = float(os.environ.get("PF_PAIR_MARGIN", "0"))
    if _pf_m > 0 and pf_t_list and pf_n_list:
        _pm_loss = torch.nn.functional.relu(_pf_m - (torch.stack(pf_t_list).mean() - torch.stack(pf_n_list).mean()))
        if ROUTE_REF:
            route_sum = route_sum + 0.5 * _pm_loss * max(1, n_items)
        else:
            qa_sum = qa_sum + 0.5 * _pm_loss * max(1, n_items)
    tot = qa_sum / max(1, n_items)
    info["_route"] = route_sum / max(1, n_items)
    if PREF_TWIN > 0 and ep.get("multifact") and not sequential and random.random() < PREF_TWIN:
        lp, pi = pref_twin_loss(w, ep, mems, saved, saved_g, dev)   # last: it may rebuild the memory state
        if lp is not None:
            tot = tot + PREF_W * lp
            info.update(pi)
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
    nt = 0.15 * (c["never_refusal"] - c["never_leak_told"]) if "never_refusal" in c else 0.0   # v22 (Carbon a6)
    return 0.4 * mem + 0.3 * c["chat_end"] + 0.3 * keep - 0.5 * c["chat_leak"] + nt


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
            if "fast_out" in k or k.endswith((".M", ".S", ".slot_values")):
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
    if os.environ.get("ONLY_LORA", "0") == "1":   # v31b: memory + abstain head frozen (v31a head kept), train only LoRA
        for m in getattr(w, "mems", [mem]):
            for p in m.parameters():
                p.requires_grad_(False)
        print("ONLY_LORA: all memory/abstain params frozen", flush=True)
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
    _cfl = float(os.environ.get("CONF_LR", 0))   # v21 (2026-12-03): abstain head (conf_*, e_absent) moved only ~.005 in 100 steps at lr 1.5e-4
    if _cfl > 0:
        named = [(n_, p_) for m in getattr(w, "mems", [mem]) for n_, p_ in m.named_parameters() if p_.requires_grad]
        conf = [p_ for n_, p_ in named if n_.split(".")[0] in ("conf_mlp", "conf_w3", "conf_w5", "near_logit", "conf_gate")]
        conf_big = [p_ for n_, p_ in named if n_.split(".")[0] in ("conf_x", "e_absent", "near_A", "near_B", "sq_A", "sq_B", "sk_A", "sk_B", "sc_w")]   # Carbon a5: 1024-dim -> 0.1x lr
        cid = {id(p_) for p_ in conf + conf_big}
        for g_ in groups:
            g_["params"] = [p_ for p_ in g_["params"] if id(p_) not in cid]
        groups.append({"params": conf, "lr": _cfl, "weight_decay": 0.0})
        if conf_big:
            groups.append({"params": conf_big, "lr": _cfl * 0.1, "weight_decay": 0.0})
        print(f"abstain-head lr: {len(conf)} params @ {_cfl}", flush=True)
    if lora_rank > 0:
        lora_mods = add_lora_all(w, lora_rank, start_layer=int(os.environ.get("LORA_START", w.hook_layer_idx + 1)))
        lora_params = [p for m in lora_mods for p in (m.A, m.B)]
        groups.append({"params": lora_params, "lr": lora_lr})
        params = params + lora_params
        print(f"LoRA r={lora_rank} on {len(lora_mods)} linears (layers {w.hook_layer_idx + 1}+)", flush=True)
    ref_ad = [p_ for p_ in getattr(w, "ref_adapters", torch.nn.ModuleDict()).parameters()]
    if ref_ad:   # v30b: gated refusal adapters
        groups.append({"params": ref_ad, "lr": float(os.environ.get("REF_ADAPTER_LR", lr))})
        params = params + ref_ad
        print(f"ref adapters: {len(ref_ad)} params tensors", flush=True)
    ROUTE_PARAMS = []
    if ROUTE_REF:   # v30: the refusal path = abstain heads of every memory layer that has one (+ gated adapters)
        for m in getattr(w, "mems", [mem]):
            if getattr(m, "abstain", None):
                ROUTE_PARAMS += [p_ for n_, p_ in m.named_parameters() if p_.requires_grad and n_.split(".")[0] in
                                 ("conf_x", "conf_mlp", "conf_w3", "conf_w5", "e_absent", "near_logit", "near_A", "near_B")]
        ROUTE_PARAMS += ref_ad
        print(f"ROUTE_REF: refusal losses update {len(ROUTE_PARAMS)} tensors only "
              f"({sum(p_.numel() for p_ in ROUTE_PARAMS)} params)", flush=True)
    groups = [g_ for g_ in groups if g_["params"]]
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
    oom_streak = 0
    for step in range(1, steps + 1):
        w.model.train()
        if MFT:
            import multifact
            multifact.CAP["n"] = multifact.curriculum_cap(step, steps) if curriculum else 8
        FACT_SPARSE_RAMP["f"] = min(1.0, max(0.0, (step / steps - 0.3) / 0.3))
        # gradient accumulation: `accum` episodes per optimizer step (effective batch = accum; steadier updates)
        opt.zero_grad()
        loss_acc, info, n_ok, info_cnt = 0.0, {}, 0, {}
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
            loss = l_ref = g_ref = info_a = None
            try:
                loss, info_a = run_multi(w, ep, dev, lam_rec=lam_rec)
                l_ref = info_a.pop("_route", None)
                if ROUTE_REF and torch.is_tensor(l_ref) and l_ref.requires_grad and ROUTE_PARAMS:
                    # v30 gradient routing (Fable f3 order): refusal grads to the refusal path ONLY, then the rest normally
                    g_ref = torch.autograd.grad(l_ref / accum, ROUTE_PARAMS, retain_graph=True, allow_unused=True)
                    (loss / accum).backward()
                    for p_, g_ in zip(ROUTE_PARAMS, g_ref):
                        if g_ is not None:
                            p_.grad = g_.detach() if p_.grad is None else p_.grad + g_.detach()
                    info_a["route"] = float(l_ref)
                else:
                    (loss / accum).backward()
                loss_acc += float(loss)
                for k_, v_ in info_a.items():
                    if isinstance(v_, (int, float)):
                        info[k_] = info.get(k_, 0.0) + float(v_)
                        info_cnt[k_] = info_cnt.get(k_, 0) + 1   # 2026-12-03 (Carbon a4): sparse keys were divided by n_ok
                n_ok += 1
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e_:
                if not isinstance(e_, torch.cuda.OutOfMemoryError) and "out of memory" not in str(e_).lower():
                    raise                                  # v20b: Triton kernels raise a plain RuntimeError on OOM
                loss = l_ref = g_ref = info_a = None
                for m_ in getattr(w, "mems", [w.memory]):
                    for _k in ("_grad_state", "_gfam_grad", "_pending", "_sem_Z", "last_fact_gate", "last_gate",
                               "last_write_gate", "last_consol_gate", "last_y_fast", "last_y_med", "last_x_in",
                               "last_slot_qn", "last_p_found"):
                        m_.__dict__[_k] = None
                import gc as _gc
                _gc.collect()
                torch.cuda.empty_cache()
                print("OOM skip episode", flush=True)
            finally:
                loss = l_ref = g_ref = info_a = None
                for m_ in getattr(w, "mems", [w.memory]):
                    for _k in ("_grad_state", "_gfam_grad", "_pending", "_sem_Z", "last_fact_gate", "last_gate",
                               "last_write_gate", "last_consol_gate", "last_y_fast", "last_y_med", "last_x_in",
                               "last_slot_qn", "last_p_found"):
                        m_.__dict__[_k] = None
                mem._grad_state = None
        if n_ok == 0:
            opt.zero_grad()
            oom_streak += 1
            if oom_streak >= 5:
                raise RuntimeError(
                    f"ALL_OOM: {oom_streak} consecutive steps had every episode OOM-skipped (GPU memory exhausted). "
                    "This slot config needs more GPU memory or a smaller stack; aborting instead of wasting the run."
                )
            continue
        oom_streak = 0
        info = {k_: v_ / max(1, info_cnt.get(k_, n_ok)) for k_, v_ in info.items()}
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
                for k_ in ("pf_told", "pf_told_vpos", "pf_never", "pf_never_fork"):
                    if k_ in info:
                        row[k_] = round(info[k_], 3)
            if CTX_NEVER > 0 and CTX_KD == 0:
                row["never_sft"] = round(info.get("never_sft", 0), 4)
            if TWIN_STATS:
                row["twin_built"] = TWIN_STATS.get("built", 0); row["twin_skip"] = TWIN_STATS.get("skip_paraphrase", 0)
            for k_ in ("route", "twin_sft", "pf_twin"):
                if k_ in info:
                    row[k_] = round(info[k_], 4)
            if PREF_TWIN > 0:   # mean chosen-minus-rejected log-prob margins since the last row (>0 = prefers the right behaviour)
                for k_ in ("told", "never", "chosen_told"):
                    xs = PREF_STATS.get(k_, [])
                    row["pref_" + k_] = round(sum(xs) / len(xs), 3) if xs else None
                    row["pref_" + k_ + "_n"] = len(xs)
                    PREF_STATS[k_] = []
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
            if CTX_NEVER > 0 and MFT and os.environ.get("NT_CHECK", "0") != "0":   # v21: eval-mode refusal probe (not in score)
                import never_told_eval as NTE
                nt = NTE.run(w, MFT, n_pairs=int(os.environ["NT_CHECK"]))
                c.update({k: v for k, v in nt.items() if k != "samples"})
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
