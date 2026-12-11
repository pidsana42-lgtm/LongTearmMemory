# Task for Gemini Neon: build a PILOT personal-memory BENCHMARK (held-out test set, never used for training)

RULES: write ONLY to ~/LongTearmMemory/dataset/pmb/pmb_pilot.jsonl (and optionally pmb_pilot_notes.md). Do not edit any other file,
do not run training, do not call modal or kaggle, do not read ~/.modal.toml, ~/.kaggle or any .env file. No real people's personal data:
all names/places/numbers must be fictional but realistic (Thai + international).

Produce exactly 40 JSON lines (one scenario per line), UTF-8, valid JSON each line:
{"id": "pmb-001", "lang": "th"|"en"|"mix", "n_facts": 2..8,
 "messages": ["user message 1", ...],          # 2-6 natural chat messages the USER sends; casual style, filler words, typos ok;
                                               # several facts may share one message; include 0-2 off-topic chit-chat sentences
 "facts": [{"value": "...", "question": "...", "answer": "...", "kind": "single"|"multi_token"|"number"|"date"}],
       # value MUST appear verbatim (same case) inside one message; ~40% of values multi-word ("white Honda Civic 2019", "สวนลุมพินี", "March 14th")
 "paraphrase_questions": [{"fact_idx": i, "question": "..."}],   # indirect/paraphrased ask for 2 facts
 "cross_lingual_questions": [{"fact_idx": i, "question": "..."}], # ask in the OTHER language (th<->en) for 1-2 facts
 "never_told": [{"question": "...", "near_fact_idx": i, "why_hard": "..."}]  # 2-3 questions about things NEVER told but
       # deliberately close to a told fact (told sister -> ask brother; told dog's name -> ask cat's name; told dentist date -> ask doctor date)
}
Mix: 14 th, 14 en, 12 mix. n_facts spread: 10 scenarios with 2-3, 15 with 4-5, 15 with 6-8.
Questions are what the user would later ask the assistant ("what's my sister's name?", "ลูกสาวผมชื่ออะไร").
Answers: short natural assistant answers containing the value.
After writing, validate the file yourself (each line parses, every value is a verbatim substring of a message) and fix problems.
