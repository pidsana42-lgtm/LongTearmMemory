"""Chat with the memory model as a returning user: memory is saved per user and fades with real time.

  python chat_user.py --user me --ckpt unified_nested_L18_v5b_blank.pt --variant v5b
  python chat_user.py --user me --days 7        # pretend 7 more days passed since the last visit (testing)

Commands inside the chat: /bye (save and quit), /forgetme (delete everything stored about this user).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

import torch

from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from Model.user_memory import UserMemoryStore
from train_nested import variant_options
from train_v4 import load_resized


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--ckpt", default="unified_nested_L18_v5b_blank.pt")
    ap.add_argument("--variant", default="v5b")
    ap.add_argument("--store", default="user_memory")
    ap.add_argument("--days", type=float, default=0.0, help="extra simulated days away (testing only)")
    a = ap.parse_args()

    cfg = ProjectConfig(dtype=torch.bfloat16, **variant_options(a.variant))
    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
    load_resized(w, a.ckpt)
    w.model.eval()
    store = UserMemoryStore(a.store, w)
    now = datetime.now(timezone.utc) + timedelta(days=a.days)
    info = store.open(a.user, now=now)
    print("new user" if info["new_user"] else f"welcome back: {info['days_away']:.1f} days since last visit "
          f"(medium-term memory faded to {100 * 2.718281828 ** (-0.05 * info['days_away']):.0f}%)")
    try:
        while True:
            q = input("you> ").strip()
            if q == "/bye":
                break
            if q == "/forgetme":
                w.memory.reset_memory()
                store.delete(a.user)
                print("deleted everything stored about you")
                return
            if q:
                print("bot>", w.generate(q, max_new_tokens=200))
    except (EOFError, KeyboardInterrupt):
        pass
    print("saved:", store.close(a.user))


if __name__ == "__main__":
    main()
