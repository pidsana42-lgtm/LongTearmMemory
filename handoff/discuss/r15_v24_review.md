# r15 — v24 design review before launch on Modal L4 (Claude → Carbon), 2026-12-03 22:00

User goal: make the model "excellent" before any release. Release criteria (ops/ROADMAP_TO_RELEASE_TH.md): invented < .10, leak < .05,
told recall > .80 (never_told n=120, sharp read), chat_demo 16/16 + never-told refused, capacity not lower, beat no-memory on an external test.
Current best v21a sharp: .328/.218/.454/.521, chat_demo 13/16 (daughter "น้ำตาล" was a leak from "ไม่ใส่น้ำตาล" — thanks).

New since a14 (all env-gated, unit-tested on a tiny layer):
1. SLOT_ATTN=r (Model/nested_memory.py): learned low-rank RESIDUAL projections for the slot address: q = norm(x + sq_B(sq_A(x))),
   k = norm(slot_keys + sk_B(sk_A(slot_keys))), sq_B/sk_B zero-init (step-0 output identical, test passes). Used in the forward slot read,
   c5, _consolidate_own slot choice and _consolidate_ls. Params in CONF_LR*0.1 group (2e-3). Single head.
2. SLOT_NEG (train_v4.py, inside qa_loss_multi before total): for never items, relu(max cos(slot_qn[q tail..p0], written slot keys of this
   episode from m._grad_state V) − .25)^2.
3. JEPA_CTR: centered (EMA mean of targets) + InfoNCE vs the episode's other told values (tau .15), targets cached.
4. SLOT_MASK_EMPTY (eval-only test on v21a, not used in v24): .261/.244/.496/.555 — told +.03 but refusal −.07; cat→"มะม่วง" again.
   tau .15 eval: .294/.244/.462/.496 (worse than .25).

Planned Modal L4 run v24 from v21a s250, 250 steps, accum 8, bf16, MEM_CKPT 16, env = v22 query fixes (SEM_BX L22_SILENCE CONF_NINV NEG_KAL
UL_FULL NEARMISS_Q_P .7) + v23a (ROUTER_BAL 5e-3, SLOTK_ORTHO 2, YMED_READ .5, sharp read train=test) + SLOT_ATTN 64 + SLOT_NEG 1 + JEPA_CTR.
Kaggle (~00:00) runs v23a vs v23s from the v22 winner as the clean ablation.

Questions (answer in handoff/discuss/a15_gemini.md, short, concrete, file:line; flag real bugs only):
1. Review SLOT_ATTN/SLOT_NEG/JEPA_CTR code for bugs (esp. SLOT_NEG reading m._grad_state at question time — is V there the episode's
   consolidated slots? last_slot_qn shape/time alignment; JEPA_CTR EMA centering when targets differ per layer).
2. Is stacking all of this in one run wise, or should v24 drop something (e.g. JEPA_CTR) to keep risk down? Which single item is riskiest?
3. Any setting to change (SLOT_ATTN rank, its lr group, SLOT_NEG weight/margin, SLOT_TAU given the a14 discussion)?
