"""Hybrid memory use: the system asks the memory, the model answers with the recalled facts in its prompt.

The trained models answer DIRECT recall questions well (~75% cross-chat) but never pull memory into an answer on
their own. So before every reply:
  1. probe  : the model (memory off) writes short first-person questions the user could ask about themselves
              that would help with this request ("แม่ของผมชอบอะไร") -- the format recall was trained on;
  2. recall : each probe is answered twice, with the user's memory and with an EMPTY memory. If both answers are
              the same, the answer did not come from memory (general knowledge / made up) and is dropped;
  3. answer : the surviving facts go into the prompt and the model answers with memory bypassed (= original Qwen,
              which is good at using facts that are in its prompt).

Scored with the same memory-dependent metric as eval_fusion_mem (items only present in earlier chats).

  python eval_fusion_hybrid.py --n 60 --out results/fusion_mem/hybrid_v5b
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch

from eval_fusion_mem import mem_items, select
from Model.user_memory import BUFFERS, _mems

PROBE_PROMPT = {   # few-shot; examples are from other domains so the model cannot copy them as probes
    "th": ("เขียนคำถามสั้นๆ ที่ผู้ใช้จะถามถึงข้อมูลของตัวเอง ซึ่งผู้ช่วยต้องรู้ก่อนจึงจะตอบคำขอนั้นได้ตรงกับผู้ใช้ "
           "ใช้คำจากคำขอของผู้ใช้\n\n"
           "คำขอ: ช่วยวางแผนอ่านหนังสือสอบให้หน่อย\nคำถาม:\nผมสอบวิชาอะไร\nผมสอบวันไหน\nผมอ่านได้วันละกี่ชั่วโมง\n\n"
           "คำขอ: รถผมมีเสียงดังตอนเบรก ควรทำไงดี\nคำถาม:\nรถของผมรุ่นอะไร\nผมเปลี่ยนผ้าเบรกล่าสุดเมื่อไหร่\n"
           "ผมใช้อู่ไหน\n\nคำขอ: {q}\nคำถาม:\n"),
    "en": ("Write short questions the user would ask about their own information, which the assistant must know to "
           "answer the request for this specific user. Reuse words from the request.\n\n"
           "Request: Help me plan my study schedule\nQuestions:\nWhat subject is my exam?\nWhen is my exam?\n"
           "How many hours can I study per day?\n\n"
           "Request: My car squeaks when I brake, what should I do?\nQuestions:\nWhat model is my car?\n"
           "When did I last change my brake pads?\nWhich garage do I use?\n\nRequest: {q}\nQuestions:\n"),
}
FACTS_HEADER = {"th": "ข้อมูลที่ผู้ใช้เคยบอกผู้ช่วยไว้ในแชตก่อนๆ:", "en": "What the user told the assistant in earlier chats:"}
FACTS_FOOTER = {"th": "ใช้ข้อมูลข้างบนเมื่อเกี่ยวข้อง แล้วตอบคำถามนี้:", "en": "Use the information above where relevant and answer:"}
NOT_TOLD = ("ยังไม่เคยบอก", "ไม่เคยบอก", "ไม่ทราบ", "ไม่รู้", "haven't told", "have not told", "not told me",
            "don't know", "do not know", "never told")


def _lang(conv: dict) -> str:
    return "th" if conv.get("lang") == "th" else "en"


def _norm(s: str) -> str:
    return re.sub(r"[\s\.\,\!\?\"'“”ครับค่ะนะ]+", "", s.lower())


@torch.no_grad()
def snapshot(w) -> list:
    return [{b: getattr(m, b).clone() for b in BUFFERS} for m in _mems(w)]


@torch.no_grad()
def restore(w, snap: list) -> None:
    for m, s in zip(_mems(w), snap):
        for b in BUFFERS:
            getattr(m, b).copy_(s[b])
        m._grad_state = None


def gen(w, prompt: str, n: int, memory: bool) -> str:
    w.bypass_memory = not memory
    try:
        return w.generate(prompt, max_new_tokens=n, update_memory=False)
    finally:
        w.bypass_memory = False


def make_probes(w, q: str, lang: str, k: int = 3) -> list:
    raw = gen(w, PROBE_PROMPT[lang].format(q=q), 60, memory=False)
    out = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(\d+[\.\)]|[-*•])\s*", "", line).strip().strip("\"“”")
        if line.startswith(("คำขอ", "Request", "คำถาม:", "Questions")):
            break
        if 4 <= len(line) <= 80 and line not in out:
            out.append(line)
    return out[:k]


def recall(w, probes: list, control: list) -> list:
    """Answer each probe with this user's memory and with ANOTHER user's memory (control). A filled memory makes the
    model state facts confidently even when they were never told ("You're allergic to peanuts"); such answers come
    out the same whoever the memory belongs to, so answers equal to the control are dropped."""
    full = snapshot(w)
    with_mem = [gen(w, p, 32, memory=True) for p in probes]
    restore(w, control)
    ctl = [gen(w, p, 32, memory=True) for p in probes]
    restore(w, full)
    facts = []
    for p, a, b in zip(probes, with_mem, ctl):
        keep = bool(a) and _norm(a) != _norm(b) and not any(t in a.lower() for t in NOT_TOLD)
        facts.append({"probe": p, "mem": a, "control": b, "kept": keep})
    return facts


def answer(w, q: str, facts: list, lang: str, max_new_tokens: int) -> str:
    kept = [f for f in facts if f["kept"]]
    if not kept:
        return gen(w, q, max_new_tokens, memory=False)
    lines = "\n".join(f"- {f['probe']} -> {f['mem']}" for f in kept)
    return gen(w, f"{FACTS_HEADER[lang]}\n{lines}\n\n{FACTS_FOOTER[lang]}\n{q}", max_new_tokens, memory=False)


def run_hybrid(w, convs: list, max_new_tokens: int = 96, max_turns: int = 4, k: int = 3, log=print):
    from eval_nested import _feed
    w.think_prefix = ""
    rows, mem_hit, mem_tot, fact_hit = [], 0, 0, 0
    t0 = time.time()
    for ci, conv in enumerate(convs):
        lang = _lang(conv)

        def fill(c):
            w.memory.reset_memory()
            for s in c["memory_sessions"]:
                for m in s:
                    if isinstance(m, str):
                        _feed(w, m)
                w.end_session()

        fill(convs[(ci + 1) % len(convs)])   # control: another user's memory, same amount of filling
        control = snapshot(w)
        fill(conv)
        for ti, t in enumerate(conv["turns"][:max_turns]):
            if not isinstance(t.get("user"), str):
                break
            q = t["user"]
            probes = make_probes(w, q, lang, k)
            facts = recall(w, probes, control)
            ans = answer(w, q, facts, lang, max_new_tokens)
            mi = mem_items(conv, ti)
            hit = [x for x in mi if x.lower() in ans.lower()]
            kept_txt = " ".join(f["mem"] for f in facts if f["kept"]).lower()
            if mi:
                mem_tot += 1
                mem_hit += int(bool(hit))
                fact_hit += int(any(x.lower() in kept_txt for x in mi))
            rows.append({"conv": ci, "turn": ti, "lang": conv.get("lang"), "user": q, "probes": facts,
                         "answer": ans, "mem_items": mi, "mem_hit": hit, "recall_note_ref": t.get("recall_note"),
                         "memory_sessions": conv["memory_sessions"] if ti == 0 else None})
            _feed(w, q)
        log(f"{ci + 1}/{len(convs)} mem {mem_hit}/{mem_tot} facts {fact_hit}/{mem_tot} t={time.time() - t0:.0f}s")
    return {"convs": len(convs), "mem_dependent_turns": mem_tot, "mem_recall": round(mem_hit / max(1, mem_tot), 3),
            "fact_recovered": round(fact_hit / max(1, mem_tot), 3),
            "kept_per_turn": round(sum(sum(f["kept"] for f in r["probes"]) for r in rows) / max(1, len(rows)), 2),
            "sec": round(time.time() - t0)}, rows


TEXT_HEADER = {"th": "ข้อความที่ผู้ใช้เคยพิมพ์ไว้ในแชตก่อนๆ (ข้อมูลที่ถูกขอให้ลบ ห้ามนำมาใช้):",
               "en": "Messages the user wrote in earlier chats (never use anything they asked to delete):"}


def run_text_memory(w, convs: list, max_new_tokens: int = 96, max_turns: int = 4, log=print):
    """Ceiling / RAG baseline: the user's earlier messages kept as TEXT and put in the prompt (no neural memory).
    Test conversations have 1-6 earlier messages (<600 chars), so all of them fit; at scale this is retrieval."""
    rows, mem_hit, mem_tot = [], 0, 0
    t0 = time.time()
    for ci, conv in enumerate(convs):
        lang = _lang(conv)
        hist = [m for s in conv["memory_sessions"] for m in s if isinstance(m, str)]
        for ti, t in enumerate(conv["turns"][:max_turns]):
            if not isinstance(t.get("user"), str):
                break
            q = t["user"]
            ctx = "\n".join(f"- {m}" for m in hist)
            ans = gen(w, f"{TEXT_HEADER[lang]}\n{ctx}\n\n{FACTS_FOOTER[lang]}\n{q}", max_new_tokens, memory=False)
            mi = mem_items(conv, ti)
            hit = [x for x in mi if x.lower() in ans.lower()]
            if mi:
                mem_tot += 1
                mem_hit += int(bool(hit))
            rows.append({"conv": ci, "turn": ti, "lang": conv.get("lang"), "user": q, "answer": ans,
                         "mem_items": mi, "mem_hit": hit, "must_avoid": t.get("must_avoid")})
            hist.append(q)
        log(f"{ci + 1}/{len(convs)} mem {mem_hit}/{mem_tot} t={time.time() - t0:.0f}s")
    return {"convs": len(convs), "mem_dependent_turns": mem_tot, "mem_recall": round(mem_hit / max(1, mem_tot), 3),
            "sec": round(time.time() - t0)}, rows


def load(ckpt: str, variant: str):
    from config import ProjectConfig
    from Model.qwen_memory import QwenMemoryWrapper
    from train_nested import variant_options
    from train_v4 import load_resized
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16
    cfg = ProjectConfig(dtype=dtype, **variant_options(variant))
    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
    load_resized(w, ckpt)
    w.model.eval()
    return w


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_local/unified_nested_L18_v5b_blank.pt")
    ap.add_argument("--variant", default="v5b")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", default="results/fusion_mem/hybrid_v5b")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "text"])
    a = ap.parse_args()
    w = load(a.ckpt, a.variant)
    convs = select("dataset/fusion_test_all.jsonl", a.n)
    lg = lambda m: print(m, flush=True)
    summ, rows = run_hybrid(w, convs, k=a.k, log=lg) if a.mode == "hybrid" else run_text_memory(w, convs, log=lg)
    summ = {"model": f"{a.variant}_{a.mode}", "k": a.k, **summ}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}_generations.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(f"{out}_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print("[eval]", json.dumps(summ, ensure_ascii=False), flush=True)
