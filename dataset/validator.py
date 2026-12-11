from __future__ import annotations

import random

from .forgetting import compute_p_recall, compute_stability
from .schema import LifeDataset


class ValidationError(Exception):
    pass


def validate_dataset(ds: LifeDataset, check_recall_match: bool = True) -> list[str]:
    """
    Validates referential integrity, temporal ordering, rehearsals consistency,
    update/absent probe rules, and forgetting curve math.
    Returns a list of error strings (empty means valid).
    """
    errors: list[str] = []
    event_map = {ev.event_id: ev for ev in ds.timeline}
    person_ids = {p.person_id for p in ds.persona.people}

    # 1. Backstory references
    for eid in ds.persona.backstory:
        if eid not in event_map:
            errors.append(f"persona.backstory references unknown event_id: {eid}")

    # 2. Timeline references & people
    for ev in ds.timeline:
        if ev.supersedes and ev.supersedes not in event_map:
            errors.append(f"{ev.event_id}: supersedes unknown event_id {ev.supersedes}")
        for rel_id in ev.related:
            if rel_id not in event_map:
                errors.append(f"{ev.event_id}: related unknown event_id {rel_id}")
        for pid in ev.participants:
            if pid not in person_ids and pid != "self":
                errors.append(f"{ev.event_id}: unknown participant {pid}")

    # 3. Sessions & turn refs vs timeline rehearsals
    turn_refs_by_event: dict[str, set[str]] = {}
    session_map = {s.session_id: s for s in ds.sessions}
    for sess in ds.sessions:
        for eid in sess.new_events + sess.rehearsed_events:
            if eid not in event_map:
                errors.append(f"{sess.session_id}: references unknown event_id {eid}")
        for turn in sess.turns:
            for eid in turn.refs:
                if eid not in event_map:
                    errors.append(
                        f"{sess.session_id} turn {turn.turn_id}: unknown ref {eid}"
                    )
                else:
                    turn_refs_by_event.setdefault(eid, set()).add(sess.session_id)

    for ev in ds.timeline:
        for reh in ev.rehearsals:
            if reh.session_id not in session_map:
                errors.append(
                    f"{ev.event_id}: rehearsal references unknown session {reh.session_id}"
                )
            elif reh.session_id not in turn_refs_by_event.get(ev.event_id, set()):
                errors.append(
                    f"{ev.event_id}: rehearsal in {reh.session_id} missing from turns[].refs"
                )

    # 4. Probes checks
    paraphrase_splits: dict[str, str] = {}
    rng = random.Random(ds.meta.seed)
    fp = ds.meta.forgetting_params

    for pr in ds.probes:
        if pr.session_id not in session_map:
            errors.append(f"{pr.probe_id}: unknown session_id {pr.session_id}")

        # Paraphrase group split consistency
        if pr.paraphrase_group in paraphrase_splits:
            if paraphrase_splits[pr.paraphrase_group] != ds.meta.split:
                errors.append(
                    f"{pr.probe_id}: paraphrase_group {pr.paraphrase_group} leaked across splits"
                )
        else:
            paraphrase_splits[pr.paraphrase_group] = ds.meta.split

        # Temporal ordering: probe.day >= event.day
        for eid in pr.target_events:
            if eid not in event_map:
                errors.append(f"{pr.probe_id}: unknown target_event {eid}")
                continue
            ev = event_map[eid]
            if pr.day < ev.day:
                errors.append(
                    f"{pr.probe_id}: probe.day ({pr.day}) < {eid}.day ({ev.day})"
                )

        if pr.q_type == "absent" and pr.target_events:
            errors.append(f"{pr.probe_id}: absent probe should have empty target_events")

        if pr.q_type == "update":
            has_supersedes = any(
                event_map[eid].supersedes is not None
                for eid in pr.target_events
                if eid in event_map
            )
            if not has_supersedes:
                errors.append(
                    f"{pr.probe_id}: update probe target_events must reference an event with supersedes"
                )

        # Forgetting math check on primary target event
        if check_recall_match and pr.target_events and pr.target_events[0] in event_map:
            ev = event_map[pr.target_events[0]]
            expected_s = compute_stability(
                ds.persona.memory_tendency,
                ev.importance,
                ev.emotion.arousal,
                pr.n_rehearsals,
                fp,
            )
            if abs(expected_s - pr.stability) > 0.05:
                errors.append(
                    f"{pr.probe_id}: stability mismatch (got {pr.stability}, expected {expected_s})"
                )
            expected_p = compute_p_recall(pr.days_since_last_rehearsal, expected_s)
            if abs(expected_p - pr.p_recall) > 1e-3:
                errors.append(
                    f"{pr.probe_id}: p_recall mismatch (got {pr.p_recall}, expected {expected_p})"
                )
            _ = rng.random()  # keep deterministic RNG alignment if needed

    return errors
