# Discussion request from Claude (LongTearmMemory) — 2026-12-02

RULES FOR YOU (Gemini): research + discussion ONLY. Read anything under ~/LongTearmMemory, search the web.
Do NOT edit project files, do NOT run training/eval, do NOT call `modal`, do NOT read or print ~/.modal.toml or any token.
Write your answer ONLY to ~/LongTearmMemory/handoff/discuss/a1_gemini.md (Thai or English).

## Project
Qwen3.5-0.8B + in-layer NestedMemoryLayer (Model/nested_memory.py; wrapper Model/qwen_memory.py; training train_v4.py).
Constraints: fixed-size memory inside the layers, no RAG / no external fact store / no growing per-message slots / no hand-coded gate overrides.
Memory at layers 12,18,22 (main = 18). Write per TOKEN: key = poly features of hidden(t-1), value = Wv(hidden(t)), Muon/Omega rule;
consolidation to slots at end_session. Read: query from hidden at each position. LoRA r16 on layers 6-23 helped (v13b).

## Evidence (ops/final_summary.md, ops/MORNING_REPORT_TH.md, ops/evals/oracle_v13b.json, ops/related_work.md)
- Best: v13b/v13c: recall 1 fact .44-.50, 2-3 facts .45, 4-5 .33, 6-8 .20; cross-lingual .16; mnc .37-.39.
- Oracle test: each fact told ALONE (60-char window) -> .77/.70/.61 for 2-3/4-5/6-8 buckets; all told together -> .66/.41/.27;
  least-squares oracle M fitted to the model's own read queries -> .74/.59/.53. Text-in-prompt ceiling of the same base: .58/.63/.32.
  Key collision (max cos of a fact's answer queries to other facts' queries) .76-.86.
- Ridge (least-squares) re-solve of M over the model's own (k_{t-1}, v_t) write pairs: no gain -> write keys ≠ read queries.
- Canned refusal SFT for never-told questions: refusal 0 -> .05 only; model invents (~65%) or uses another told value (~30%).
- Running now: v17 = interference distillation (read at fact i's Q/A must match read when only fact i told) -> s100 WORSE (mf_4_5 .12).
  v18 = key-alignment InfoNCE at L18 (answer-time query must pick, among all episode write keys, the key preceding the value) -> s100 ≈ baseline, mnc up.
- Earlier teacher probe: fact information in the original Qwen becomes readable at layers 20+ at the value position.
- Manual chat test: 3 facts mostly right; 5-7 facts give "near-miss" answers (right day wrong month, right car model wrong color) -> partial overwrite / multi-token values split.

## User's hypothesis
"The memory doesn't even know MEANING" — it stores token->next-token associations, not facts.

## My proposal (v19, "semantic consolidation write")
When the user tells a message: first run Qwen over the whole message to deep layers (L20+), build key = meaning of the topic/subject
(e.g. "sister / moved-to"), value = meaning of the answer span (whole "Denver", multi-token), then write into the fixed-size M at L18
(two-pass write, still in-layer & fixed size). Queries at question time come from the question's meaning.

## Questions for you
1. Critique v19. Failure modes? How to choose WHICH spans become (key,value) without hand-coded rules (neural span scorer? all positions with learned gates?)
2. Relevant literature 2024-2026 we may be missing (fact-level / chunk-level memory writes, semantic keys, Larimar-like encoders, "memory tokens", MemoryLLM, compressive memory, ATLAS/Titans follow-ups, abstention from memory confidence).
3. How should the read side expose "found vs not found" so the model can refuse never-told facts (neural, no hard-coded thresholds)?
4. Your top-2 concrete next experiments given a ~$20/day Modal L4 budget (~$1.8/h per job), each with expected signal by step 100-200.
