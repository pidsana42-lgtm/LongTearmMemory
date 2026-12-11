from __future__ import annotations

from pathlib import Path
import random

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


def build_sample_dataset(seed: int = 1234) -> LifeDataset:
    """Generates a valid sample synthetic life dataset (life_00001.json)."""
    rng = random.Random(seed)
    fp = ForgettingParams()

    meta = Meta(
        life_id="life_00001",
        schema_version="1.0",
        language="th",
        split="train",
        seed=seed,
        generator="synthetic_v1",
        start_date="2026-01-01",
        n_days=90,
        forgetting_params=fp,
    )

    persona = Persona(
        name="อาริยา (Aria)",
        age=27,
        occupation="นักวิจัยอิสระ",
        location="กรุงเทพฯ",
        traits=["ช่างสังเกต", "ใจเย็น"],
        speaking_style="สุภาพ เป็นกันเอง",
        backstory=["e0001"],
        memory_tendency=0.9,
        people=[
            Person(
                person_id="p01",
                name="ต้น",
                relation="เพื่อนสนิท",
                closeness=0.7,
                first_met_day=-400,
                is_interlocutor=True,
            )
        ],
    )

    timeline = [
        TimelineEvent(
            event_id="e0001",
            day=0,
            time="09:00",
            kind="fact",
            summary="อาริยาชอบดื่มกาแฟดำไม่ใส่น้ำตาล",
            details=EventDetails(who=["self"], what="ชอบกาแฟดำไม่ใส่น้ำตาล"),
            triple=Triple(subject="self", relation="likes_drink", object="กาแฟดำไม่ใส่น้ำตาล"),
            participants=["self"],
            topic=["food", "habit"],
            importance=0.6,
            emotion=Emotion(label="neutral", valence=0.1, arousal=0.1),
        ),
        TimelineEvent(
            event_id="e0042",
            day=12,
            time="12:10",
            kind="episode",
            summary="ไปกินก๋วยเตี๋ยวเรือกับต้นที่อนุสาวรีย์ฯ",
            details=EventDetails(
                who=["self", "p01"],
                where="อนุสาวรีย์ชัยสมรภูมิ",
                what="กินก๋วยเตี๋ยวเรือ",
                objects=["ก๋วยเตี๋ยวเรือ"],
            ),
            participants=["p01"],
            topic=["food", "hangout"],
            importance=0.15,
            emotion=Emotion(label="neutral", valence=0.1, arousal=0.1),
        ),
        TimelineEvent(
            event_id="e0050",
            day=15,
            time=None,
            kind="preference",
            summary="ต้นเปลี่ยนมาชอบชาเขียวเย็นแทนกาแฟ",
            details=EventDetails(who=["p01"], where=None, what="ชอบชาเขียวเย็น"),
            triple=Triple(subject="p01", relation="likes_drink", object="ชาเขียวเย็น"),
            participants=["p01"],
            topic=["food", "preference"],
            importance=0.5,
            emotion=Emotion(label="neutral", valence=0.0, arousal=0.2),
            supersedes="e0001",
            related=["e0001"],
            rehearsals=[Rehearsal(session_id="s020", day=30, type="mentioned")],
        ),
    ]

    sessions = [
        Session(
            session_id="s009",
            day=12,
            start_time="18:30",
            end_time="18:45",
            gap_hours=26.0,
            interlocutor="p01",
            new_events=["e0042"],
            rehearsed_events=[],
            sleep_after=True,
            turns=[
                Turn(
                    turn_id=1,
                    speaker="p01",
                    text="เที่ยงนี้ก๋วยเตี๋ยวเรือที่อนุสาวรีย์ฯ อร่อยดีนะ",
                    refs=["e0042"],
                ),
                Turn(
                    turn_id=2,
                    speaker="self",
                    text="ใช่เลย วันหลังไปซ้ำกันอีกนะ",
                    refs=["e0042"],
                ),
            ],
        ),
        Session(
            session_id="s020",
            day=30,
            start_time="10:00",
            end_time="10:15",
            gap_hours=432.0,
            interlocutor="p01",
            new_events=[],
            rehearsed_events=["e0050"],
            sleep_after=True,
            turns=[
                Turn(
                    turn_id=1,
                    speaker="p01",
                    text="ช่วงนี้ยังสั่งชาเขียวเย็นเหมือนเดิมเลย",
                    refs=["e0050"],
                ),
                Turn(
                    turn_id=2,
                    speaker="self",
                    text="จำได้สิ ว่าต้นเปลี่ยนมาดื่มชาเขียวเย็นแล้ว",
                    refs=["e0050"],
                ),
            ],
        ),
    ]

    # Probe on day 57 for e0042 (45 days after day 12, 0 rehearsals)
    ev42 = timeline[1]
    s42 = compute_stability(
        persona.memory_tendency, ev42.importance, ev42.emotion.arousal, 0, fp
    )
    p42 = compute_p_recall(45.0, s42)
    lbl42 = sample_recall_label(p42, fp.partial_band, rng)

    probes = [
        Probe(
            probe_id="q0310",
            session_id="s020",
            day=57,
            target_events=["e0042"],
            q_type="episode_detail",
            question="วันนั้นที่ไปกินก๋วยเตี๋ยวเรือกับต้น เราไปกินกันที่ไหนนะ?",
            paraphrase_group="pg_e0042_where",
            gap_days=45.0,
            n_rehearsals=0,
            days_since_last_rehearsal=45.0,
            stability=s42,
            p_recall=p42,
            recall_label=lbl42,
            kept_details=["where"] if lbl42 != "forgotten" else [],
            ground_truth="อนุสาวรีย์ชัยสมรภูมิ",
            target_answer=(
                "อนุสาวรีย์ชัยสมรภูมิ"
                if lbl42 == "full"
                else ("จำได้ลางๆ ว่าแถวอนุสาวรีย์ฯ" if lbl42 == "partial" else "จำไม่ได้แล้ว")
            ),
            acceptable_answers=["อนุสาวรีย์ชัยสมรภูมิ", "อนุสาวรีย์ฯ"],
        )
    ]

    return LifeDataset(
        meta=meta, persona=persona, timeline=timeline, sessions=sessions, probes=probes
    )


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent / "life_00001.json"
    ds = build_sample_dataset()
    errs = validate_dataset(ds)
    if errs:
        print("Validation errors:", errs)
    else:
        ds.save_json(out_path)
        print(f"Generated and validated: {out_path}")
        print(
            f"Probe q0310 -> stability={ds.probes[0].stability}, "
            f"p_recall={ds.probes[0].p_recall}, label={ds.probes[0].recall_label}"
        )
