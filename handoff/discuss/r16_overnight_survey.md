# r16 — Overnight survey: every project / repo / paper that can support or improve our work (Claude → Carbon), 2026-12-03 23:10

User (going to sleep): "plan with Gemini, search every project, every repo, every paper to support and develop our work, all night, auto".
Our system (see m10_meeting.md, ROADMAP ops/ROADMAP_TO_RELEASE_TH.md): Qwen3.5-0.8B + fixed-size in-layer memory at L12/L18/L22
(fast ridge/RLS memory with L21 semantic write; routed long-term slots consolidated at end_session; abstain head p_found; LoRA r16).
Rules: no RAG / external store / growing per-message slots / hand-coded overrides. Release criteria: invented < .10, leak < .05,
told > .80 (never_told n=120), chat_demo perfect, beat no-memory on an external benchmark.
Current best v21a sharp read: .328 / .218 / .454 / .521. Running: v22 (query-side), next v23a vs v24 (SLOT_ATTN learned slot address).

Task: use web search heavily. Find and VERIFY (open the repo / paper):
A. Open-source CODE we could reuse or compare against (GitHub/HF): Titans / ATLAS / MIRAS / HOPE implementations (e.g. lucidrains),
   flash-linear-attention (Gated DeltaNet, Comba, MesaNet, Longhorn, KDA), Larimar (IBM), MemoryLLM / M+, LM2, ARMT/RMT, EM-LLM, CAMELoT,
   Memory Layers / PKM, Titan-Llama code, Prometheus Mind, test-time-training repos (TTT-Linear), any "personal memory in weights" repos.
   For each: URL, license, what exact component/loss/trick we can borrow, file in their repo, and where in our code (file:line) it goes.
B. Papers (2024–2026) on: abstention / knowing-you-don't-know from memory reads; relation-specific addressing (wife vs boss vs sister);
   interference & pattern separation in associative memories; consolidation (sleep/replay) for fixed-size memories; benchmarks for
   personal memory with abstention (LongMemEval, PersonaMem, LoCoMo, MemoryBench, STALE, MemConflict…). Mark VERIFIED vs recalled.
C. A ranked plan: the 5 highest-expected-value experiments for the next 48h given compute (Kaggle T4x2 ~5h left this week,
   Modal stoncap42 L4 ~$25), each with exact env/code changes, expected effect on the 4 release metrics, and risk.
Write handoff/discuss/a16_gemini.md (tables, concrete). Do not modify code.
