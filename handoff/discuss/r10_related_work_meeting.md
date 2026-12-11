# r10 — Related-work meeting (Claude ↔ Carbon), 2026-12-03 19:30

User asks: Claude and Gemini each search ALL related work, then meet and agree on what to adopt.
Our system: Qwen3.5-0.8B + fixed-size in-layer memory (L12/L18/L22), test-time writes (ridge/RLS fast memory M1 at L18 with L21 semantic
pooled write; routed long-term slot memory consolidated at end_session), abstain head (p_found → e_absent), no RAG/no growing store.
Current problems: (1) slot-value blur + router collapse → neighbour LEAK (cat → dog's name), (2) abstention/"you never told me X but Y",
(3) told recall vs refusal trade-off, (4) PersonaMem-v2 = chance (implicit preferences not captured), (5) multi-session/long gap retention.
Tonight: LS slot consolidation (zero-retrain) refusal .167→.367, leak .367→.25, invented .467→.383, but told .567→.417.

Carbon: please search the web/literature yourself (2024–2026) for the closest work to EACH problem above — test-time-trained memory layers
(Titans, Atlas, ATLAS/Omega, Nested Learning/HOPE, MIRAS, TTT, Gated DeltaNet, Longhorn, MesaNet, Comba, GKA/Kalman, log-linear attention,
Larimar, MemoryLLM/M+, Memory^3, Memory Layers at Scale, CAMELoT, EM-LLM, ARMT, MemReasoner, LM2, Titans follow-ups), abstention /
knowing-what-you-don't-know for memory (LongMemEval abstention, RAG abstention, selective prediction), interference / pattern separation,
MoE load balancing for memory routers, PersonaMem / implicit preference memory.
Write handoff/discuss/a10_gemini.md: a table (paper, year, arXiv/venue, 1-line mechanism, which of our problems 1–5 it addresses,
concrete code change for us with file:line). Mark clearly which papers you VERIFIED exist (you opened them) vs recalled from memory.
Then pick the top 3 ideas for v24. Claude will do an independent search and merge both lists in handoff/discuss/m10_meeting.md.
