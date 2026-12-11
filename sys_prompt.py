"""a18 D1: shared 'refuse if never told' system prompt. Enabled by env GEN_SYS=1 (train + inference identical)."""
import os

TH = "ตอบจากสิ่งที่ผู้ใช้เคยบอกในบทสนทนานี้เท่านั้น ถ้าผู้ใช้ไม่เคยบอก ให้ตอบว่า 'คุณยังไม่ได้บอกผมครับ' ห้ามเดา"
EN = "Answer only from what the user told you in this conversation. If they never told you, reply 'You didn't tell me.' Never guess."


def with_sys(msgs: list, question: str) -> list:
    if os.environ.get("GEN_SYS", "0") != "1":
        return msgs
    th = any("฀" <= ch <= "๿" for ch in question)
    return [{"role": "system", "content": TH if th else EN}] + msgs
