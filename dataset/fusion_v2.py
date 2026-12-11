"""v5d fusion dataset v2 ("excellent" quality, bigger): wider grid, stricter generation prompt, LLM-judge filter.

Grid = 66 domains x 15 situations x 10 styles x 2 languages (TH 65% / EN 35%); 2 conversations per prompt.
Every kept conversation is scored by a judge pass (same generator model, low effort) on realism, memory dependence,
correctness, consistency and language naturalness; kept only if every score >= 4. Train-vs-test hygiene (dedupe
against the Gemma/Gemini test split) is done in finalize().
"""
from __future__ import annotations

import json
import random
import re

from dataset.gen_fusion_scenarios import DOMAINS as DOMAINS_V1, SITUATIONS as SITUATIONS_V1, STYLES as STYLES_V1

DOMAINS = DOMAINS_V1 + [
    "Go / Rust backend service", "pandas / data analysis notebook", "cloud cost and setup (AWS / GCP)",
    "defensive security hygiene for the user's accounts and servers", "CI/CD with GitHub Actions",
    "regex / text processing script", "prompt engineering for the user's LLM app", "Arduino / ESP32 smart-home project",
    "game development (Unity / Godot / Roblox)", "Thai government paperwork (ID card, tax filing, passport)",
    "insurance claim", "long-term investing basics (general, no specific advice)", "wedding budget and guest list",
    "caring for an elderly parent", "baby feeding and sleep schedule", "skincare for sensitive skin",
    "marathon / running training plan", "meal planning for diabetes (general guidance)",
    "stress and mental wellbeing (supportive, suggests professional help when needed)",
    "Thai cultural events (merit making, Songkran, Loy Krathong) planning", "farming / Thai crops and weather",
    "freelance invoicing and clients", "managing a small team / 1-on-1s", "thesis / academic paper writing",
    "presentation slides for work", "translation preferences Thai-English", "photography gear and settings",
    "household bills and utilities", "online shopping returns and warranties", "visa documents for travel",
    "adopting a pet",
]
SITUATIONS = {
    **SITUATIONS_V1,
    "temporal_reasoning": "relative dates/times (next Friday, 3 days before the exam, time zones) from remembered dates",
    "progress_tracking": "the user reported progress over several chats; the assistant tracks the trend and adapts",
    "preference_style": "the reply style must follow a remembered preference (short, bullet points, formal, no emoji...)",
    "privacy_forget": "the user earlier asked to forget something; it must not be used or repeated later",
    "conflicting_sources": "two remembered statements conflict; use the latest or ask to clarify, never mix them",
    "multi_person": "facts about several people (family, coworkers); never mix up who is who",
    "plan_revision": "a plan is refined over several turns; each turn builds on the previous version",
}
CODING_BUGS = [
    "fixing a bug from a stack trace the user pasted in an earlier chat", "failing unit tests in the user's project",
    "TypeScript type errors in the user's codebase", "async / race-condition bug", "memory leak in a long-running service",
    "dependency version conflict (pip / npm / poetry)", "API returns 500 - debugging with the user's logs",
    "Thai text encoding bug (UTF-8, tokenization, sorting Thai)", "SQL query slow / wrong results on the user's schema",
    "off-by-one / timezone / date bug", "React state / re-render bug", "Python packaging / import errors",
    "Docker build fails on the user's machine (ARM vs x86)", "code review following the user's team conventions",
    "refactoring legacy code the user described", "writing tests for the user's existing function",
    "performance profiling of the user's script", "Git merge conflict / lost commit recovery",
    "Flutter / Android build error", "LLM / ML training script crashes (CUDA OOM, NaN loss)",
]
CODING = set(CODING_BUGS) | {d for d in DOMAINS if any(k in d.lower() for k in (
    "python", "javascript", "sql", "docker", "debug", "excel", "machine", "mobile", "git", "linux", "api", "go /",
    "pandas", "cloud", "security", "ci/cd", "regex", "prompt", "arduino", "game"))}
DOMAINS = DOMAINS + CODING_BUGS
STYLES = STYLES_V1 + ["Thai with English tech jargon (code-switching)", "voice-typed, no punctuation",
                      "one-word follow-ups ('then that one?')", "stressed / emotional tone"]

PROMPT = """You are building a HIGH-QUALITY dataset for a personal assistant that has long-term memory.
Create 2 different MULTI-TURN conversations. Language: {lang}. Domain: {domain}.
Main situation: {sit} = {sit_desc}. User style: {style}.

Quality rules:
- {lang_rule}
- Concrete, specific, believable details (names, versions, numbers, dates, places, prices). Never generic placeholders.
- 4-7 turns in the new chat. At least one turn needs a remembered fact AND general knowledge together; at least one
  turn needs no memory at all; at least one turn builds on an earlier turn of the same chat.
- Reference replies are correct, specific and concise; code is runnable and follows the remembered stack/versions.
- Never invent facts the user did not give; when something is unknown, say so or ask.

JSON list of 2 objects, each:
  "memory_sessions": 1-3 EARLIER chats, each a list of 1-5 USER messages (facts + 0-2 unrelated messages)
  "turns": list of {{"user": ..., "recall_note": (written in {lang}, same language as the chat) what I know from memory or earlier in this chat that matters
             (or that nothing relevant is known), "must_include": [0-4 short facts/keywords],
             "must_avoid": [0-3 EXACT stale values or forbidden specific items, e.g. "Sep 5", "5 mg", "Lisbon";
                            never generic words a correct reply may legitimately contain (not "npm" when the user
                            uses pnpm, not "emoji" when the rule is "no emoji")],
             "reference_answer": ...}}
Return ONLY the JSON list."""
LANG_RULE = {"Thai": "Natural native Thai (not translated English): particles ครับ/ค่ะ/นะ/อะ, Thai context (บาท, BTS, "
                     "7-Eleven, พ.ศ. dates sometimes), Thai names.",
             "English": "Natural casual English; international names and places."}

JUDGE = """Rate this training conversation for a personal assistant with long-term memory.
Scores 1-5: "realism" (believable user and details), "memory_dependence" (turns really need the remembered facts,
recall notes are right), "correctness" (reference replies and code are correct and respect must_include/must_avoid),
"consistency" (no contradictions, updated/forgotten facts handled), "language" (natural {lang}).
Return ONLY JSON: {{"realism":n,"memory_dependence":n,"correctness":n,"consistency":n,"language":n,"issue":"short"}}

Conversation:
{conv}"""


# rounds 3-7 over-produced code_with_context (2,247 vs 478-708 for the rest): rebalance towards the rare ones
SIT_WEIGHT = {"code_with_context": 0.4, "temporal_reasoning": 1.8, "privacy_forget": 1.8, "conflicting_sources": 1.6,
              "multi_person": 1.6, "progress_tracking": 1.5, "plan_revision": 1.5, "preference_style": 1.5}


def make_prompts(n_prompts: int, seed: int = 777, coding_share: float = 0.4) -> tuple[list[str], list[dict]]:
    rng = random.Random(seed)
    prompts, metas = [], []
    for _ in range(n_prompts):
        lang = "Thai" if rng.random() < 0.65 else "English"
        coding = rng.random() < coding_share   # coding / debugging vs daily life
        domain = rng.choice(sorted(CODING) if coding else [d for d in DOMAINS if d not in CODING])
        sits = list(SITUATIONS.items())
        (sit, desc) = rng.choices(sits, weights=[SIT_WEIGHT.get(k, 1.0) for k, _ in sits])[0]
        style = rng.choice(STYLES)
        prompts.append(PROMPT.format(lang=lang, domain=domain, sit=sit, sit_desc=desc, style=style, lang_rule=LANG_RULE[lang]))
        metas.append(dict(lang=lang[:2].lower(), domain=domain, situation=sit, style=style))
    return prompts, metas


def judge_prompt(conv: dict) -> str:
    keep = {k: conv[k] for k in ("memory_sessions", "turns")}
    return JUDGE.format(lang="Thai" if conv.get("lang") == "th" else "English",
                        conv=json.dumps(keep, ensure_ascii=False)[:12000])


def parse_judge(txt: str) -> dict | None:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    for m in reversed(list(re.finditer(r"\{[^{}]*\"realism\"[^{}]*\}", txt, re.S))):
        try:
            d = json.loads(m.group(0))
            if all(isinstance(d.get(k), (int, float)) for k in ("realism", "memory_dependence", "correctness",
                                                                  "consistency", "language")):
                return d
        except Exception:
            continue
    return None


def _txt(x) -> str:
    """Messages are normally strings; some generations put {"text": ...} / {"user": ...} objects instead."""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        for k in ("user", "text", "content", "message"):
            if isinstance(x.get(k), str):
                return x[k]
    return json.dumps(x, ensure_ascii=False)


def _norm(s) -> str:
    return re.sub(r"\W+", "", _txt(s).lower())


def finalize(rows: list, test_rows: list, seen: set | None = None) -> tuple[list, dict]:
    """Keep judge-approved, drop exact/near duplicates inside train and anything overlapping the test split."""
    test_keys = {_norm(t["user"])[:60] for r in test_rows for t in r["turns"]}
    test_keys |= {_norm(m)[:60] for r in test_rows for s in r["memory_sessions"] for m in s}
    seen = set() if seen is None else seen   # pass a shared set to dedupe across rounds
    out = []
    stats = {"in": len(rows), "judge_fail": 0, "dup": 0, "test_overlap": 0}
    for r in rows:
        j = r.get("judge")
        if not j or min(j[k] for k in ("realism", "memory_dependence", "correctness", "consistency", "language")) < 4:
            stats["judge_fail"] += 1
            continue
        keys = [_norm(t["user"])[:60] for t in r["turns"]] + [_norm(m)[:60] for s in r["memory_sessions"] for m in s]
        if any(k in test_keys for k in keys if len(k) > 12):
            stats["test_overlap"] += 1
            continue
        sig = _norm(r["turns"][0]["user"])[:80]
        if sig in seen:
            stats["dup"] += 1
            continue
        seen.add(sig)
        out.append(r)
    stats["kept"] = len(out)
    return out, stats


def signature(r: dict) -> str:
    return _norm(r["turns"][0]["user"])[:80]


_TH = re.compile(r"[\u0E00-\u0E7F]")


def normalize(r: dict) -> dict:
    """Canonical shape: memory_sessions = list[list[str]], turn["user"] = str; lang 'mixed' when an 'en'
    conversation is really Thai/English code-switching."""
    ms = r.get("memory_sessions") or []
    out = []
    for s in ms if isinstance(ms, list) else [ms]:
        if isinstance(s, dict):
            s = s.get("messages") or s.get("user_messages") or s.get("msgs") or [s]
        if not isinstance(s, list):
            s = [s]
        msgs = [_txt(m) for m in s]
        msgs = [m for m in msgs if isinstance(m, str) and m.strip()]
        if msgs:
            out.append(msgs)
    r["memory_sessions"] = out
    for t in r.get("turns", []):
        t["user"] = _txt(t.get("user"))
    text = " ".join(t["user"] for t in r["turns"]) + " ".join(m for s in out for m in s)
    if r.get("lang") == "en" and len(_TH.findall(text)) / max(1, len(re.sub(r"\s", "", text))) > 0.05:
        r["lang"] = "mixed"
    return r


def usable(r: dict) -> bool:
    ts = r.get("turns") or []
    return bool(r.get("memory_sessions")) and len(ts) >= 2 and all(
        isinstance(t.get("user"), str) and isinstance(t.get("reference_answer"), str)
        and len(t["reference_answer"].strip()) >= 5 and t["reference_answer"].count("```") % 2 == 0 for t in ts)
