# PMB Pilot Benchmark Notes (`pmb_pilot.jsonl`)

Held-out pilot personal-memory benchmark (never for training). All people, phone numbers, addresses, clinics, hotels, companies, and schedules are fictional.

## Summary Statistics

- **Scenarios:** 40 (`pmb-001` through `pmb-040`), UTF-8 JSONL
- **Language mix:** 14 `th` (`pmb-001`–`pmb-014`), 14 `en` (`pmb-015`–`pmb-028`), 12 `mix` (`pmb-029`–`pmb-040`)
- **`n_facts` distribution (total = 198 facts):**
  - 2–3 facts: 10 scenarios (5×2, 5×3)
  - 4–5 facts: 15 scenarios (7×4, 8×5)
  - 6–8 facts: 15 scenarios (5×6, 5×7, 5×8)
- **Messages per scenario:** 2–6 natural chat messages (casual tone, filler words, occasional typos, 0–2 off-topic chit-chat remarks, multiple facts often sharing a message)
- **Fact `kind` distribution:**
  - `multi_token`: 76 (38.4%)
  - `single`: 51 (25.8%)
  - `number`: 36 (18.2%)
  - `date`: 35 (17.7%)
  - Values containing spaces (multi-word including dates/quantities): 116 / 198 (58.6%)
- **Probe counts:**
  - Direct fact Q&A: 198
  - `paraphrase_questions`: 80 (2 distinct facts per scenario; indirect phrasing in the same language as the direct question)
  - `cross_lingual_questions`: 79 (1–2 per scenario; `th`→`en`, `en`→`th`, and opposite-language probes for `mix`)
  - `never_told`: 112 (2–3 near-miss unanswerable traps per scenario linked via `near_fact_idx`)

## Validation Checks Run

All checks passed with **0 errors**:
1. Exactly 40 UTF-8 lines, valid JSON per line, exact required schema keys, sequential IDs `pmb-001`–`pmb-040`.
2. Exact language mix (14 `th`, 14 `en`, 12 `mix`) and exact `n_facts` spread (10 in 2–3, 15 in 4–5, 15 in 6–8).
3. Every `facts[i].value` appears verbatim (exact case) in at least one string in `messages` and in `facts[i].answer`.
4. All `paraphrase_questions`, `cross_lingual_questions`, and `never_told` indices are valid and non-duplicative within each group.
5. `paraphrase_questions` stay in the same language as their target direct question; `cross_lingual_questions` switch language (`th<->en`); `mix` messages genuinely combine Thai and English.
