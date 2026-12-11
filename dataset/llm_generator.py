from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
import os
from pathlib import Path
import random
import threading
import time
from typing import Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from .forgetting import compute_p_recall, compute_stability, sample_recall_label
from .schema import (
    Emotion,
    EventDetails,
    ForgettingParams,
    LifeDataset,
    Meta,
    Person,
    Persona,
    Probe,
    Rehearsal,
    Session,
    TimelineEvent,
    Triple,
    Turn,
)
from .validator import validate_dataset


DEFAULT_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


# ---------- Pydantic schemas for Gemini Structured Output ----------

class PersonOut(BaseModel):
    person_id: str
    name: str
    relation: str
    closeness: float = Field(ge=0.0, le=1.0)
    first_met_day: int
    is_interlocutor: bool = True


class PersonaOut(BaseModel):
    name: str
    age: int
    occupation: str
    location: str
    traits: list[str]
    speaking_style: str
    memory_tendency: float = Field(ge=0.3, le=1.0)
    people: list[PersonOut]


class EventOut(BaseModel):
    event_id: str
    day: int
    time: Optional[str] = None
    kind: Literal["episode", "fact", "preference", "relationship"]
    summary: str
    who: list[str]
    where: Optional[str] = None
    what: str
    objects: list[str] = []
    triple_subject: Optional[str] = None
    triple_relation: Optional[str] = None
    triple_object: Optional[str] = None
    participants: list[str]
    topic: list[str]
    importance: float = Field(ge=0.0, le=1.0)
    emotion_label: str = "neutral"
    valence: float = Field(ge=-1.0, le=1.0)
    arousal: float = Field(ge=0.0, le=1.0)
    supersedes: Optional[str] = None
    related: list[str] = []


class LifePlanOut(BaseModel):
    persona: PersonaOut
    backstory_event_ids: list[str]
    timeline: list[EventOut]


class TurnOut(BaseModel):
    turn_id: int
    speaker: str  # "self" or person_id
    text: str
    refs: list[str] = []


class SessionOut(BaseModel):
    session_id: str
    day: int
    start_time: str
    end_time: str
    gap_hours: float
    interlocutor: str
    new_events: list[str]
    rehearsed_events: list[str]
    turns: list[TurnOut]
    sleep_after: bool = True


class SessionsOut(BaseModel):
    sessions: list[SessionOut]


class ProbeTemplateOut(BaseModel):
    target_events: list[str]
    q_type: Literal[
        "single_fact",
        "episode_detail",
        "temporal",
        "update",
        "multi_hop",
        "person",
        "absent",
    ]
    question: str
    paraphrase_group: str
    kept_details: list[str]
    ground_truth: str
    partial_answer: str
    forgotten_answer: str
    acceptable_answers: list[str]


class ProbesOut(BaseModel):
    probes: list[ProbeTemplateOut]


# ---------- Generator Logic ----------

def call_structured(
    client: genai.Client,
    models: list[str],
    prompt: str,
    schema: type[BaseModel],
):
    last_err: Exception | None = None
    for model_name in models:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.8,
                ),
            )
            return schema.model_validate_json(resp.text), model_name
        except Exception as e:
            last_err = e
            err_str = str(e)
            print(f"[warn] model {model_name} failed: {err_str[:200]}", flush=True)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                time.sleep(20)
            elif "503" in err_str or "UNAVAILABLE" in err_str:
                time.sleep(15)
    raise RuntimeError(f"All models failed: {last_err}")


def generate_life(
    client: genai.Client,
    models: list[str],
    life_id: str,
    split: Literal["train", "val", "test"] = "train",
    language: str = "th",
    n_days: int = 60,
    n_events: int = 12,
    n_sessions: int = 8,
    n_probes: int = 10,
    seed: int = 1234,
    difficulty: Literal["normal", "hard"] = "normal",
) -> tuple[LifeDataset, str]:
    rng = random.Random(seed)
    fp = ForgettingParams()
    lang_desc = "Thai (ภาษาไทยธรรมชาติ สะกดถูกต้อง ไม่ปนตัวอักษรภาษาอื่นในคำไทย)" if language == "th" else "English"

    hard_plan_extra = ""
    if difficulty == "hard":
        hard_plan_extra = """
- HARD DIFFICULTY REQUIREMENTS:
  - Create at least 2 multi-step `supersedes` chains (e.g., event A -> superseded by B -> superseded by C later).
  - Create at least 3 `related` multi-hop event clusters across distant days.
  - Include realistic distractors: similar activities involving DIFFERENT people or DIFFERENT locations on different days.
  - Include subtle preferences and fact updates that require careful temporal tracking."""

    # Step 1: Persona + Timeline
    plan_prompt = f"""
Create a realistic synthetic life timeline in {lang_desc} for a long-term memory AI benchmark.
Requirements:
- 1 main persona (with 3-5 people in `people`, person_id like "p01", "p02", ...).
- Exactly {n_events} timeline events from day 0 to day {n_days}.
  - event_id must be "e0001", "e0002", ... in chronological order of `day`.
  - Include at least 2 backstory events on day 0 and list them in `backstory_event_ids`.
  - Include a mix of kinds: "episode", "fact", "preference", "relationship".
  - Include at least 1 event that `supersedes` an earlier event (e.g., preference/job/habit change), and at least 1 `related` link.
  - `participants` must only contain valid `person_id`s from `people` or "self".
  - Keep `importance` varied (0.1 to 0.95) and `arousal` varied (0.05 to 0.9).{hard_plan_extra}
"""
    plan, used_model_1 = call_structured(client, models, plan_prompt, LifePlanOut)

    # Normalize event IDs / valid participants safely
    valid_people = {p.person_id for p in plan.persona.people}
    events_by_id: dict[str, TimelineEvent] = {}
    timeline: list[TimelineEvent] = []
    for ev in sorted(plan.timeline, key=lambda x: x.day):
        parts = [pid for pid in ev.participants if pid in valid_people or pid == "self"]
        if not parts:
            parts = ["self"]
        triple = (
            Triple(
                subject=ev.triple_subject,
                relation=ev.triple_relation,
                object=ev.triple_object,
            )
            if ev.triple_subject and ev.triple_relation and ev.triple_object
            else None
        )
        t_ev = TimelineEvent(
            event_id=ev.event_id,
            day=max(0, ev.day),
            time=ev.time,
            kind=ev.kind,
            summary=ev.summary,
            details=EventDetails(
                who=[w for w in ev.who if w in valid_people or w == "self"] or ["self"],
                where=ev.where,
                what=ev.what,
                objects=ev.objects,
            ),
            triple=triple,
            participants=parts,
            topic=ev.topic,
            importance=ev.importance,
            emotion=Emotion(
                label=ev.emotion_label, valence=ev.valence, arousal=ev.arousal
            ),
            supersedes=ev.supersedes if ev.supersedes in events_by_id else None,
            related=[r for r in ev.related if r in events_by_id],
            rehearsals=[],
        )
        events_by_id[t_ev.event_id] = t_ev
        timeline.append(t_ev)

    backstory = [eid for eid in plan.backstory_event_ids if eid in events_by_id]

    # Step 2: Multi-session conversations
    timeline_summary = json.dumps(
        [
            {"event_id": e.event_id, "day": e.day, "kind": e.kind, "summary": e.summary, "participants": e.participants}
            for e in timeline
        ],
        ensure_ascii=False,
    )
    people_summary = json.dumps(
        [{"person_id": p.person_id, "name": p.name, "relation": p.relation} for p in plan.persona.people],
        ensure_ascii=False,
    )

    sess_prompt = f"""
Given this persona ({plan.persona.name}, speaking style: {plan.persona.speaking_style}),
people: {people_summary},
and timeline events: {timeline_summary}

Generate exactly {n_sessions} chat sessions in {lang_desc} spread across days 1 to {n_days}.
Rules:
- session_id: "s001", "s002", ... in chronological order of `day`.
- `interlocutor` must be a valid `person_id` from `people`.
- Each session has 4-6 natural conversation turns (`speaker`: "self" or `interlocutor`).
- `refs` in turns must reference valid `event_id`s whose `day <= session.day`.
- Events mentioned for the first time in a session go into `new_events`; earlier events brought up again go into `rehearsed_events`.
- Every id in `new_events` and `rehearsed_events` MUST appear in at least one turn's `refs` in that session.
"""
    sess_out, _ = call_structured(client, models, sess_prompt, SessionsOut)

    sessions: list[Session] = []
    for s in sorted(sess_out.sessions, key=lambda x: x.day):
        interlocutor = s.interlocutor if s.interlocutor in valid_people else plan.persona.people[0].person_id
        turns: list[Turn] = []
        refs_in_sess: set[str] = set()
        for t in s.turns:
            valid_refs = [
                eid for eid in t.refs
                if eid in events_by_id and events_by_id[eid].day <= s.day
            ]
            refs_in_sess.update(valid_refs)
            spk = "self" if t.speaker == "self" else interlocutor
            turns.append(Turn(turn_id=t.turn_id, speaker=spk, text=t.text, refs=valid_refs))

        new_evs = [eid for eid in s.new_events if eid in refs_in_sess]
        reh_evs = [eid for eid in s.rehearsed_events if eid in refs_in_sess and eid not in new_evs]

        sessions.append(
            Session(
                session_id=s.session_id,
                day=s.day,
                start_time=s.start_time,
                end_time=s.end_time,
                gap_hours=max(1.0, s.gap_hours),
                interlocutor=interlocutor,
                new_events=new_evs,
                rehearsed_events=reh_evs,
                turns=turns,
                sleep_after=s.sleep_after,
            )
        )

    # Sync timeline rehearsals strictly from session turns
    seen_first: set[str] = set()
    for sess in sessions:
        mentioned_in_sess: set[str] = set()
        for t in sess.turns:
            for eid in t.refs:
                mentioned_in_sess.add(eid)
        for eid in sorted(mentioned_in_sess):
            if eid not in seen_first:
                seen_first.add(eid)
            else:
                events_by_id[eid].rehearsals.append(
                    Rehearsal(session_id=sess.session_id, day=sess.day, type="mentioned")
                )

    hard_probe_extra = ""
    if difficulty == "hard":
        hard_probe_extra = """
- HARD DIFFICULTY PROBES:
  - Prioritize `multi_hop` (combining 2-3 distant events), `temporal` (which happened earlier/later), `update` (asking for the latest state after multiple supersedes), and hard-negative `absent` probes (plausible-sounding events that NEVER happened)."""

    # Step 3: Probes + deterministic Ebbinghaus labels
    probe_prompt = f"""
Based on these timeline events: {timeline_summary}
Generate {n_probes} memory probe questions in {lang_desc} to test recall.
Rules:
- Include diverse `q_type`: "single_fact", "episode_detail", "temporal", "update", "multi_hop", "person", "absent".
- For `q_type == "absent"`, `target_events` MUST be [] and `ground_truth` should state that the event never happened.
- For `q_type == "update"`, `target_events` MUST include an event_id that has `supersedes != null`.
- Provide `ground_truth` (full memory), `partial_answer` (vague/partial recall), `forgotten_answer` (politely doesn't remember), and `acceptable_answers`.
- `paraphrase_group` should be e.g. "pg_e0003_what".{hard_probe_extra}
"""
    probes_out, _ = call_structured(client, models, probe_prompt, ProbesOut)

    last_session = sessions[-1] if sessions else None
    probes: list[Probe] = []
    for idx, pr in enumerate(probes_out.probes, start=1):
        valid_targets = [eid for eid in pr.target_events if eid in events_by_id]
        if pr.q_type == "absent":
            valid_targets = []
        elif not valid_targets:
            continue

        if pr.q_type == "update" and not any(events_by_id[eid].supersedes for eid in valid_targets):
            upd_evs = [e.event_id for e in timeline if e.supersedes is not None]
            if upd_evs:
                valid_targets = [upd_evs[0]]
            else:
                continue

        if valid_targets:
            primary_ev = events_by_id[valid_targets[0]]
            max_ev_day = max(events_by_id[eid].day for eid in valid_targets)
            min_probe_day = min(n_days, max_ev_day + 1)
            probe_day = rng.randint(
                min(max_ev_day + 3, n_days),
                max(min_probe_day, n_days),
            )
            probe_day = max(probe_day, max_ev_day)
            prior_rehearsals = [r for r in primary_ev.rehearsals if r.day <= probe_day]
            n_reh = len(prior_rehearsals)
            last_day = prior_rehearsals[-1].day if prior_rehearsals else primary_ev.day
            days_since = float(max(0, probe_day - last_day))
            gap_days = float(max(0, probe_day - primary_ev.day))

            s_val = compute_stability(
                plan.persona.memory_tendency,
                primary_ev.importance,
                primary_ev.emotion.arousal,
                n_reh,
                fp,
            )
            p_rec = compute_p_recall(days_since, s_val)
            lbl = sample_recall_label(p_rec, fp.partial_band, rng)
        else:
            probe_day = n_days
            n_reh = 0
            days_since = float(n_days)
            gap_days = float(n_days)
            s_val = 0.0
            p_rec = 0.0
            lbl = "forgotten"

        target_ans = (
            pr.ground_truth
            if lbl == "full"
            else (pr.partial_answer if lbl == "partial" else pr.forgotten_answer)
        )

        # Pick session on or before probe_day
        sess_match = [s for s in sessions if s.day <= probe_day]
        sess_id = sess_match[-1].session_id if sess_match else (last_session.session_id if last_session else "s001")

        probes.append(
            Probe(
                probe_id=f"q{idx:04d}",
                session_id=sess_id,
                day=probe_day,
                target_events=valid_targets,
                q_type=pr.q_type,
                question=pr.question,
                paraphrase_group=pr.paraphrase_group,
                gap_days=gap_days,
                n_rehearsals=n_reh,
                days_since_last_rehearsal=days_since,
                stability=s_val,
                p_recall=p_rec,
                recall_label=lbl,
                kept_details=pr.kept_details if lbl != "forgotten" else [],
                ground_truth=pr.ground_truth,
                target_answer=target_ans,
                acceptable_answers=pr.acceptable_answers,
            )
        )

    ds = LifeDataset(
        meta=Meta(
            life_id=life_id,
            schema_version="1.0",
            language=language,
            split=split,
            seed=seed,
            generator=used_model_1,
            start_date="2026-01-01",
            n_days=n_days,
            forgetting_params=fp,
        ),
        persona=Persona(
            name=plan.persona.name,
            age=plan.persona.age,
            occupation=plan.persona.occupation,
            location=plan.persona.location,
            traits=plan.persona.traits,
            speaking_style=plan.persona.speaking_style,
            backstory=backstory,
            memory_tendency=plan.persona.memory_tendency,
            people=[Person(**p.model_dump()) for p in plan.persona.people],
        ),
        timeline=timeline,
        sessions=sessions,
        probes=probes,
    )
    return ds, used_model_1


def _generate_one_worker(
    idx: int,
    total: int,
    start_idx: int,
    api_keys: list[str],
    model_pair: list[str],
    alternate: bool,
    split_mode: str,
    lang: str,
    days: int,
    events: int,
    sessions: int,
    probes: int,
    out_dir: Path,
    skip_existing: bool,
    max_retries: int,
    difficulty: Literal["normal", "hard"],
    print_lock: threading.Lock,
) -> bool:
    life_id = f"life_{idx:05d}"
    out_path = out_dir / f"{life_id}.json"
    if skip_existing and out_path.exists():
        with print_lock:
            print(f"[SKIP] {life_id} already exists")
        return True

    pos = idx - start_idx
    if split_mode == "auto":
        if pos < int(total * 0.8):
            split: Literal["train", "val", "test"] = "train"
        elif pos < int(total * 0.9):
            split = "val"
        else:
            split = "test"
    else:
        split = split_mode  # type: ignore[assignment]

    if alternate and len(model_pair) >= 2:
        offset = pos % len(model_pair)
        models = model_pair[offset:] + model_pair[:offset]
    else:
        models = list(model_pair)

    api_key = api_keys[pos % len(api_keys)]
    client = genai.Client(api_key=api_key)
    for attempt in range(1, max_retries + 1):
        seed = 1000 + idx + (attempt - 1) * 10000
        try:
            ds, used_model = generate_life(
                client=client,
                models=models,
                life_id=life_id,
                split=split,
                language=lang,
                n_days=days,
                n_events=events,
                n_sessions=sessions,
                n_probes=probes,
                seed=seed,
                difficulty=difficulty,
            )
            errs = validate_dataset(ds)
            if errs:
                with print_lock:
                    print(f"[RETRY {attempt}/{max_retries}] {life_id} validation errors: {errs}")
                continue
            ds.save_json(out_path)
            with print_lock:
                print(
                    f"[OK] {out_path} (split={split}, model={used_model}, "
                    f"events={len(ds.timeline)}, sessions={len(ds.sessions)}, probes={len(ds.probes)})",
                    flush=True,
                )
            return True
        except Exception as e:
            err_str = str(e)
            with print_lock:
                print(f"[RETRY {attempt}/{max_retries}] {life_id} error: {err_str[:200]}", flush=True)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                time.sleep(45)
    with print_lock:
        print(f"[FAIL] {life_id} failed after {max_retries} attempts", flush=True)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic life datasets using Google AI Studio")
    parser.add_argument("--count", type=int, default=1, help="Number of life datasets to generate")
    parser.add_argument("--start-idx", type=int, default=2, help="Starting life index (e.g. 2 -> life_00002.json)")
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite", help="Primary Gemini model")
    parser.add_argument("--fallback-model", type=str, default="gemini-3.1-flash-lite", help="Fallback / alternate Gemini model")
    parser.add_argument("--alternate", action="store_true", help="Alternate primary model round-robin between --model and --fallback-model")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel worker threads")
    parser.add_argument("--max-retries", type=int, default=3, help="Max retries per life dataset")
    parser.add_argument("--no-skip-existing", action="store_true", help="Overwrite existing files")
    parser.add_argument("--lang", type=str, default="th", choices=["th", "en"])
    parser.add_argument("--split", type=str, default="auto", choices=["auto", "train", "val", "test"])
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--events", type=int, default=12)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--probes", type=int, default=10)
    parser.add_argument("--difficulty", type=str, default="normal", choices=["normal", "hard"])
    parser.add_argument("--out-dir", type=str, default="dataset/generated")
    args = parser.parse_args()

    load_env_file(Path(__file__).resolve().parent.parent / ".env")
    keys_raw = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY") or ""
    api_keys = [k.strip() for k in keys_raw.split(",") if k.strip()]
    if not api_keys:
        raise SystemExit("GEMINI_API_KEYS / GEMINI_API_KEY not found in environment or .env")

    model_pair = [args.model]
    if args.fallback_model and args.fallback_model != args.model:
        model_pair.append(args.fallback_model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print_lock = threading.Lock()

    indices = [args.start_idx + i for i in range(args.count)]
    ok_count = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futures = [
            ex.submit(
                _generate_one_worker,
                idx,
                args.count,
                args.start_idx,
                api_keys,
                model_pair,
                args.alternate,
                args.split,
                args.lang,
                args.days,
                args.events,
                args.sessions,
                args.probes,
                out_dir,
                not args.no_skip_existing,
                args.max_retries,
                args.difficulty,
                print_lock,
            )
            for idx in indices
        ]
        for fut in as_completed(futures):
            if fut.result():
                ok_count += 1

    print(f"Done: {ok_count}/{args.count} datasets ready in {out_dir}")


if __name__ == "__main__":
    main()
