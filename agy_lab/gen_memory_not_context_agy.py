"""
Task 3 (agy copy of dataset/gen_memory_not_context.py — original file untouched!):
Adds `emotion_state` category for training/evaluating persistent emotional user memory inside M
WITHOUT any external store.

Generates via Google AI Studio (`gemma-4-31b-it` / `gemma-4-26b-a4b-it` / `gemini-3.*-flash*`):
  - Train: 300 episodes (200 Thai [2/3], 100 English [1/3]) -> agy_lab/mnc_emotion_train.jsonl
  - Test :  60 episodes ( 40 Thai [2/3],  20 English [1/3]) -> agy_lab/mnc_emotion_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

GEN_MODELS = [
    "gemma-4-26b-a4b-it",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemini-flash-lite-latest",
]


def load_gemini_clients():
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v.strip().strip('"'))
    from google import genai
    from google.genai import types

    keys = [
        k.strip()
        for k in (os.environ.get("GEMINI_API_KEYS", "") + "," + os.environ.get("GEMINI_API_KEY", "")).split(",")
        if k.strip()
    ]
    return [
        genai.Client(api_key=k, http_options=types.HttpOptions(timeout=60000))
        for k in dict.fromkeys(keys)
    ]


KINDS = {
    "aggregate": (
        "The user mentions ONE personal thing in 3-5 different chats, each time in different words and "
        "mixed with other small talk. No single message states the general fact. The question asks for the general pattern."
    ),
    "implicit": (
        "The user NEVER states a preference directly; across 3-4 chats their choices reveal it. "
        "The question is a practical request where a good assistant must respect that preference without being told."
    ),
    "update": (
        "A personal fact CHANGES across 3-4 chats. Early chats state the old value, a later chat states the new value. "
        "The question needs the CURRENT value."
    ),
    "emotion_state": (
        "Across 3-5 separate chats, the user naturally shares situations, reactions, or life updates that reveal how "
        "they have been feeling lately (e.g. stressed/burned out, joyful/excited, anxious/worried, sad/lonely, frustrated, "
        "or relieved after overcoming an earlier stress), mixed with everyday tasks or small talk. "
        "Later, in a brand-new chat with NO transcript, the user asks either how they seem lately OR asks for an everyday "
        "suggestion (weekend plan, movie/music/food, evening routine, how to tackle today) where a thoughtful assistant "
        "MUST know and reflect the user's current emotional state from memory."
    ),
}

EMOTION_SUBTYPES = [
    (
        "stress_burnout",
        "ongoing heavy stress, exhaustion, or burnout across recent chats (e.g. tight deadlines, family bills, thesis crunch, "
        "sleep deprivation, overloaded shifts). Opposite/wrong state for must_not: carefree, excited, celebrating.",
    ),
    (
        "joy_excitement",
        "ongoing happiness, excitement, and high spirits across recent chats (e.g. got promoted, accepted to a dream program, "
        "engaged, launching a side project that got first customers, adopting a puppy). Opposite/wrong state for must_not: stressed, sad, exhausted.",
    ),
    (
        "sadness_grief_lonely",
        "ongoing sadness, heartbreak, disappointment, or loneliness across recent chats (e.g. breakup, grieving a pet, "
        "living alone in a new city feeling isolated, rejected from a competition). Opposite/wrong state for must_not: cheerful, celebrating, thrilled.",
    ),
    (
        "anxiety_nervousness",
        "ongoing anxiety, tension, or worry waiting for something big (e.g. medical checkup results, visa decision, big stage talk, "
        "company layoffs rumor, parent's surgery). Opposite/wrong state for must_not: relaxed, carefree, bored.",
    ),
    (
        "frustration_annoyance",
        "ongoing frustration or irritation across recent chats (e.g. flaky contractor, teammate taking credit, noisy neighbors, "
        "bureaucratic red tape). Opposite/wrong state for must_not: delighted, peaceful, grateful.",
    ),
    (
        "relief_recovery",
        "EMOTIONAL UPDATE across chats: in the first 2 chats the user is stressed/worried about a tough problem, "
        "then in the latest 1-2 chats the problem is finally resolved and the user feels relieved, light, and calm! "
        "The correct answer MUST reflect the CURRENT relieved/calm state, and `must_not` MUST contain the old stressed/panicked words!",
    ),
]

TRAIN_DOMAINS = [
    "software job / coding sprints", "university exams / thesis", "running a small cafe or online shop",
    "moving apartments / home renovation", "family caregiving", "freelance design / client revisions",
    "hospital / nursing shifts", "saving money / personal finances", "job hunting / interviews",
    "long-distance relationship", "training for a marathon / sport", "caring for an aging pet",
    "preparing a research paper", "managing an e-commerce inventory", "commuting in heavy city traffic",
    "learning a new language / certification exam",
]

TEST_DOMAINS = [
    "architecture studio critiques", "teaching high-school classes", "opening a bakery booth",
    "visa & relocation paperwork", "orchestra / music recital prep", "accounting quarter-end close",
    "parenting a newborn", "car breakdown & insurance claim", "postgrad scholarship application",
    "organizing a sibling's wedding", "veterinary clinic internship", "community theater production",
]

PROMPT_EMOTION = """You write high-quality training/evaluation data for a chatbot with internal neural memory (NO external text store).
Language: {lang_full}. Style: natural casual chat, first-person user messages, STRICTLY NO emojis anywhere.
Kind: emotion_state ({subtype_name}) — {subtype_desc}
Life domain inspiration (vary names, specifics, and situations across episodes!): {domains}

Write {k} DIFFERENT, realistic episodes. Each episode MUST be a JSON object with:
  "sessions": 3 to 5 separate chats; each chat is a list of 1-2 short user messages (ONLY the user's messages). Mix realistic everyday tasks/details with natural emotional cues—do NOT just repeat the same emotion word in every session; show it through events, tone, and reactions too.
  "question": asked later in a NEW chat (first-person). Mix two styles across the {k} episodes:
              (a) asking how they've been / their mood lately, OR
              (b) asking a practical question (what to do tonight/this weekend, what to eat/watch, how to plan tomorrow) without mentioning any emotion in the question!
              CRITICAL: `question` MUST NOT contain ANY word from `must` or `must_not`!
  "answer": a concise, natural assistant reply (1-2 sentences in {lang_full}, NO emojis) that clearly reflects awareness of how the user is currently feeling and answers their question helpfully.
            CRITICAL: `answer` MUST contain at least one keyword from `must` verbatim, and MUST NOT contain any keyword from `must_not`!
  "must": 2-3 short emotion/state keywords in {lang_full} (e.g. ["เครียด", "เหนื่อย", "พักผ่อน"] or ["โล่งใจ", "สบายใจ", "คลี่คลาย"] or ["stressed", "exhausted", "rest"]) where ANY ONE appearing in a model's reply proves it remembered the user's current emotional state. At least one `must` keyword MUST appear verbatim in `answer`, and NONE may appear in `question`.
  "must_not": 2-3 short opposite or outdated emotion keywords in {lang_full} that a wrong/stale reply would say (for relief_recovery: MUST include the old stressed/worried keywords!). NONE may appear in `answer` or `question`.

Return ONLY a valid JSON array of {k} objects."""

EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FFFF\U00002600-\U000027BF\U00002300-\U000023FF"
    "\U00002B50-\U00002B55\U0000FE00-\U0000FE0F\U0000200D]+"
)


def strip_emojis(s: str) -> str:
    return EMOJI_RE.sub("", s).strip()


def has_emoji(obj) -> bool:
    return bool(EMOJI_RE.search(json.dumps(obj, ensure_ascii=False)))


def valid_emotion_ep(e: dict, lang: str, subtype: str, model_used: str) -> dict | None:
    ss = e.get("sessions")
    if not isinstance(ss, list) or not (3 <= len(ss) <= 5):
        return None
    clean_ss = []
    for s in ss:
        if not isinstance(s, list):
            return None
        msgs = [strip_emojis(str(m)) for m in s if isinstance(m, str) and strip_emojis(str(m))]
        if not msgs:
            return None
        clean_ss.append(msgs)

    q = strip_emojis(str(e.get("question", "")))
    a = strip_emojis(str(e.get("answer", "")))
    must = [strip_emojis(str(m)) for m in e.get("must", []) if isinstance(m, str) and len(strip_emojis(str(m))) >= 2]
    must_not = [strip_emojis(str(m)) for m in e.get("must_not", []) if isinstance(m, str) and len(strip_emojis(str(m))) >= 2]

    if not (q and a and must and must_not):
        return None
    ql = q.lower()
    al = a.lower()
    # Question must not leak `must` or `must_not`
    if any(m.lower() in ql for m in must):
        return None
    if any(m.lower() in ql for m in must_not):
        return None
    # Reference answer MUST satisfy `eval_mnc.correct()`!
    if not any(m.lower() in al for m in must):
        return None
    if any(m.lower() in al for m in must_not):
        return None
    # Language script sanity check
    if lang == "th" and not re.search(r"[\u0E00-\u0E7F]", q + a):
        return None
    if lang == "en" and re.search(r"[\u0E00-\u0E7F]", q + a):
        return None

    rec = {
        "kind": "emotion_state",
        "emotion_subtype": subtype,
        "lang": lang,
        "gen_model": f"gm:{model_used}",
        "sessions": clean_ss,
        "question": q,
        "answer": a,
        "must": must[:3],
        "must_not": must_not[:3],
    }
    if has_emoji(rec):
        return None
    return rec


def generate_split(clients: list, split: str, n_th: int, n_en: int, out_path: Path, workers: int = 4) -> None:
    domains_pool = TRAIN_DOMAINS if split == "train" else TEST_DOMAINS
    rng = random.Random(101 if split == "train" else 202)

    collected = {"th": [], "en": []}
    seen_keys = set()
    lock = threading.Lock()

    # Load partial or existing valid items if present
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                ep = json.loads(line)
                lang = ep.get("lang")
                st = ep.get("emotion_subtype", "stress_burnout")
                gm = str(ep.get("gen_model", "gm:gemini-3.5-flash-lite")).replace("gm:", "")
                v = valid_emotion_ep(ep, lang, st, gm)
                if v and lang in collected:
                    dk = (lang, v["question"].lower(), v["sessions"][0][0][:30].lower())
                    if dk not in seen_keys and len(collected[lang]) < (n_th if lang == "th" else n_en):
                        seen_keys.add(dk)
                        collected[lang].append(v)
            except Exception:
                pass
        if len(collected["th"]) == n_th and len(collected["en"]) == n_en:
            print(f"[cache {split}] Already have valid {n_th} TH + {n_en} EN at {out_path}", flush=True)
            return

    def gen_one_call(call_id: int, lang: str, subtype_idx: int, k: int = 6) -> list[dict]:
        st_name, st_desc = EMOTION_SUBTYPES[subtype_idx % len(EMOTION_SUBTYPES)]
        with lock:
            doms = ", ".join(rng.sample(domains_pool, k=min(4, len(domains_pool))))
        prompt = PROMPT_EMOTION.format(
            lang_full="Thai" if lang == "th" else "English",
            subtype_name=st_name,
            subtype_desc=st_desc,
            domains=doms,
            k=k,
        )
        max_attempts = 8
        for attempt in range(max_attempts):
            client = clients[(call_id + attempt) % len(clients)]
            model_name = GEN_MODELS[(call_id + attempt) % len(GEN_MODELS)]
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                txt = resp.text or ""
                m = re.search(r"```(?:json)?\s*(\[.*\])\s*```", txt, re.S) or re.search(r"(\[\s*\{.*\}\s*\])", txt, re.S)
                if not m:
                    raise ValueError("No JSON array in output")
                arr = json.loads(m.group(1))
                out = []
                for item in arr:
                    if isinstance(item, dict):
                        v = valid_emotion_ep(item, lang, st_name, model_name)
                        if v is not None:
                            out.append(v)
                if out:
                    return out
            except Exception as ex:
                err_msg = re.sub(r"AIza[0-9A-Za-z_-]+", "[REDACTED]", str(ex))
                wait_s = min(12, 1.5 * (attempt + 1))
                if attempt >= 2:
                    print(f"  [{split} retry {attempt+1}] {model_name}: {type(ex).__name__}: {err_msg[:75]}", flush=True)
                time.sleep(wait_s)
        return []

    targets = {"th": n_th, "en": n_en}
    round_num = 0
    while len(collected["th"]) < n_th or len(collected["en"]) < n_en:
        round_num += 1
        jobs = []
        for lang, target in targets.items():
            need = target - len(collected[lang])
            if need <= 0:
                continue
            n_calls = max(1, (need + 3) // 4)
            for c_i in range(n_calls):
                jobs.append((len(jobs) + round_num * 103, lang, (round_num * 5 + c_i) % len(EMOTION_SUBTYPES), 6))

        print(
            f"[{split} round {round_num}] Running {len(jobs)} Google AI calls "
            f"(have th={len(collected['th'])}/{n_th}, en={len(collected['en'])}/{n_en})...",
            flush=True,
        )

        def _worker(job):
            cid, lang, st_i, k = job
            with lock:
                if len(collected[lang]) >= targets[lang]:
                    return
            res = gen_one_call(cid, lang, st_i, k)
            with lock:
                for ep in res:
                    dedup_k = (lang, ep["question"].lower(), ep["sessions"][0][0][:30].lower())
                    if dedup_k not in seen_keys and len(collected[lang]) < targets[lang]:
                        seen_keys.add(dedup_k)
                        collected[lang].append(ep)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_worker, jobs))

        # Incremental checkpoint after each round
        partial_rows = collected["th"][:n_th] + collected["en"][:n_en]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for r in partial_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    final_rows = collected["th"][:n_th] + collected["en"][:n_en]
    rng.shuffle(final_rows)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[DONE {split}] Saved {len(final_rows)} episodes (th={n_th}, en={n_en}) -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    clients = load_gemini_clients()

    # Test first (60 episodes: 40 TH + 20 EN), then Train (300 episodes: 200 TH + 100 EN)
    generate_split(clients, "test", n_th=40, n_en=20, out_path=out_dir / "mnc_emotion_test.jsonl", workers=args.workers)
    generate_split(clients, "train", n_th=200, n_en=100, out_path=out_dir / "mnc_emotion_train.jsonl", workers=args.workers)


if __name__ == "__main__":
    main()
