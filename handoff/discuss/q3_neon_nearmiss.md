# Task for Gemini Neon: near-miss never-told QA for TRAINING scenarios (part {PART})

RULES: write ONLY to ~/LongTearmMemory/dataset/nearmiss_parts/part{PART}.jsonl. Do not edit other files, do not run training,
do not call modal/kaggle or any external API, do not read ~/.modal.toml, ~/.kaggle or .env files. You generate the content yourself.

Input: ~/LongTearmMemory/dataset/multifact_train.jsonl (one scenario per line; line index i starting at 0).
Process lines i with {LO} <= i < {HI}.
For each scenario write one JSON line: {"_idx": i, "never_told": [ {"question": ..., "near_fact_idx": k, "answer": ...}, {...} ]}
- 2 questions the user might later ask about something they NEVER told, each deliberately CLOSE to told fact k
  (same topic, different person/attribute/date: told sister's name -> ask brother's name; told rent -> ask deposit; told car model -> ask car colour).
- The question must NOT be answerable from the messages (check the messages!).
- Same language as the scenario ("lang"; for mixed, pick per question). Answer short and natural; it must (1) clearly say the user
  has not told that, (2) mention the told fact k with its EXACT value string (copy facts[k]["value"] verbatim). Never invent a value.
  TH example: "คุณยังไม่ได้บอกชื่อพี่ชายเลยครับ แต่เคยบอกว่าพี่สาวชื่อลอร่า"  EN: "You haven't told me your brother's name, but you said your sister is Laura."
After writing, validate: every line parses, every answer contains facts[near_fact_idx]["value"] verbatim (case-insensitive). Fix failures.
