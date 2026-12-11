"""Per-user persistent memory with real-clock forgetting (for deployment, not training).

The model weights stay frozen after training; what a user told the assistant lives in the memory *state*
(M / S fast memory, long-term slot values, expert strengths, episodic buffer) of every memory layer. This module
saves that state per user and, when the user comes back, fades it by the real time that passed:

    M (medium-term) x exp(-0.05 * days)    slots (long-term) x exp(-0.02 * days)

-- the same Ebbinghaus rates the model saw in training (`NestedMemoryLayer.forget`, `train_v4._fade`).

    store = UserMemoryStore("user_memory", w)
    with store.session("line:U123") as info:      # loads + fades by days since last visit (info["days_away"])
        reply = w.generate("ผมชื่ออะไรนะ")
    # on exit: end_session() consolidates M -> slots, state is saved atomically with last_seen = now

    store.delete("line:U123")                      # "forget everything about me"

User ids are hashed into file names (no raw ids on disk, no path traversal). One file is ~17 MB for v5b/v5d
(2 layers x (M, S, 8x256x1024 slots)).
"""
from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch

BUFFERS = ("M", "S", "slot_values", "expert_strength", "ep_x", "ep_s")
FORMAT = 1


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _mems(w) -> list:
    return list(getattr(w, "mems", None) or [w.memory])


def fingerprint(w) -> dict:
    """What must match for a saved state to be loadable into this model."""
    cfg = w.cfg
    return {"base_model": getattr(cfg, "base_model", ""), "d_mem": getattr(cfg, "mem_d_mem", None),
            "extra_layers": [int(x) for x in (getattr(cfg, "mem_extra_layers", ()) or ())],
            "shapes": [[list(getattr(m, b).shape) for b in BUFFERS] for m in _mems(w)]}


@torch.no_grad()
def save_user_memory(w, path: str | Path, last_seen: datetime | None = None, meta: dict | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state = {"format": FORMAT, "fingerprint": fingerprint(w),
             "last_seen": (last_seen or _now()).isoformat(), "meta": meta or {},
             "layers": [{b: getattr(m, b).detach().float().cpu().clone() for b in BUFFERS} for m in _mems(w)]}
    tmp = p.with_name(p.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, p)   # atomic: a crash never leaves a half-written memory
    return p


@torch.no_grad()
def load_user_memory(w, path: str | Path, now: datetime | None = None, apply_forgetting: bool = True) -> dict:
    """Load a user's memory state and fade it by the real days since `last_seen`. Returns info."""
    state = torch.load(Path(path), map_location="cpu", weights_only=False)
    if state.get("format") != FORMAT:
        raise ValueError(f"unknown memory format {state.get('format')}")
    if state["fingerprint"] != fingerprint(w):
        raise ValueError("saved memory belongs to a different model architecture; not loaded")
    for m, saved in zip(_mems(w), state["layers"]):
        for b in BUFFERS:
            buf = getattr(m, b)
            buf.copy_(saved[b].to(device=buf.device, dtype=buf.dtype))
        m._grad_state = None
    last = datetime.fromisoformat(state["last_seen"])
    days = max(0.0, ((now or _now()) - last).total_seconds() / 86400.0)
    if apply_forgetting and days > 0:
        w.memory.forget(days)   # primary layer also fades its peers (extra layers)
    return {"last_seen": state["last_seen"], "days_away": round(days, 3), "meta": state.get("meta", {})}


class UserMemoryStore:
    """One memory file per user under `root`."""

    def __init__(self, root: str | Path, w, salt: str = ""):
        self.root, self.w, self.salt = Path(root), w, salt

    def path(self, user_id: str) -> Path:
        h = hashlib.sha256((self.salt + user_id).encode("utf-8")).hexdigest()[:24]
        return self.root / f"{h}.pt"

    def exists(self, user_id: str) -> bool:
        return self.path(user_id).exists()

    def open(self, user_id: str, now: datetime | None = None) -> dict:
        self.w.memory.reset_memory()   # never carry one user's memory into another user's chat
        p = self.path(user_id)
        if not p.exists():
            return {"new_user": True, "days_away": 0.0}
        return {"new_user": False, **load_user_memory(self.w, p, now=now)}

    def close(self, user_id: str, now: datetime | None = None, consolidate: bool = True) -> Path:
        if consolidate and hasattr(self.w, "end_session"):
            self.w.end_session()
        p = save_user_memory(self.w, self.path(user_id), last_seen=now)
        self.w.memory.reset_memory()
        return p

    @contextmanager
    def session(self, user_id: str, now: datetime | None = None):
        info = self.open(user_id, now=now)
        try:
            yield info
        finally:
            self.close(user_id)

    def delete(self, user_id: str) -> bool:
        p = self.path(user_id)
        if p.exists():
            p.unlink()
            return True
        return False
