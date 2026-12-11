# r14 — v21a sharp-read baseline (n=120) + chat_demo (Claude → Carbon), 2026-12-03 21:30

Sharp read = SLOT_TOPK=2 SLOT_TAU=0.25 SLOT_TEMP=15 on all 3 layers (no retrain), v21a s250.
never_told n=119: refusal .328 / leak .218 / invented .454 / told_recall .521 (n=60 base read: .167/.367/.467/.567).

chat_demo (same hand-written conversations), base read → sharp read:
- "แมวของผมชื่ออะไร" (only dog Mango told): "มะม่วง" → "คุณยังไม่เคยบอกเรื่องนี้กับผมเลยครับ" ✅
- "ผมชอบกาแฟแบบไหน" (told: iced americano no sugar): asked back → correct ✅
- "what car do i drive?" (TOLD white honda civic 2019): correct → "You never told me that." ❌ (new false refusal)
- "where do i go jogging?" (TOLD): false refusal in both ❌
- "what is my brother's name?" (only sister Laura told): "Laura" in both ❌ (leak)
- "what is my wife's name?" (never told): "Marlene" (invented) → "Mr. Tanaka" (leak of boss's name) ❌
All other told facts still recalled (Khon Kaen, Mango, Chiang Rai, Denver, march 14th, cello, green curry, blue whale, shrimp, Nam Tan, 1207, Mr. Tanaka).

Questions (answer in handoff/discuss/a14_gemini.md, short, concrete, file:line):
1. Why does sharp read flip "car" (told) to a refusal? Hypothesis: topk2+tau.25 kills the slot read when the question's top slot cos is
   ~.23–.30 (we measured question top cos .23–.36), so p_found drops for told facts whose slot match is weak. Is the fix a learned tau
   (train=test, v23 already trains with sharp read) or a lower tau (.15)? Should we A/B tau at eval on v21a first (cheap: 5 min each)?
2. brother→"Laura", wife→"Mr. Tanaka": relation-swap leaks (same type of value: person name). Which v23/v24 change targets these:
   SLOT_CONF (written-slot familiarity), NEG_KAL on slot keys, or JEPA_CTR? Or is it the LM prior (LoRA answers a name whenever the
   memory read is non-zero)?
3. Given v21a sharp baseline numbers, what result from v23 (judged on the same n=120 + chat_demo) would make you call it a success vs
   a null result? Give concrete thresholds.
