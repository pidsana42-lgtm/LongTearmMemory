#!/bin/zsh
# Resumable Long-Story Multi-Session Dataset generation using Kaggle Benchmarks credits ($10/day).
# Refreshes the 1-hour kbench auth token each round and stops cleanly at $9.00/day.
set -u
cd ~/LongTearmMemory/ops/kbench || exit 1
export LM_MODEL=${LM_MODEL:-google/gemini-3.1-flash-lite-preview}
export LS_TARGET_N=${LS_TARGET_N:-3500}
export LS_BATCH=${LS_BATCH:-12}
export LS_NJOBS=${LS_NJOBS:-6}
OUT=~/LongTearmMemory/dataset/longstory_multisession.jsonl

for r in $(seq 1 40); do
  u=$(/opt/anaconda3/bin/kaggle benchmarks quota 2>/dev/null | awk '/Daily/{gsub("\\$","",$2); print $2}')
  n=$([ -f "$OUT" ] && wc -l < "$OUT" | tr -d ' ' || echo 0)
  echo "$(date '+%H:%M') round=$r model=$LM_MODEL used=\$${u:-?} stories=$n/$LS_TARGET_N"
  if [ -n "$u" ] && [ "$(echo "$u >= 9.75" | bc)" -eq 1 ]; then
    echo "QUOTA_STOP (daily used=\$$u >= \$9.75)"
    break
  fi
  /opt/anaconda3/bin/kaggle benchmarks auth -y >/dev/null 2>&1
  set -a; [ -f .env ] && source .env; set +a
  python3 gen_longstory_kb.py
  n=$([ -f "$OUT" ] && wc -l < "$OUT" | tr -d ' ' || echo 0)
  if [ "$n" -ge "$LS_TARGET_N" ]; then
    echo "ALL_DONE ($n stories)"
    break
  fi
done

# Auto-split 90% train / 10% test (deterministic by story_id)
python3 -c '
import json, os
src = os.path.expanduser("~/LongTearmMemory/dataset/longstory_multisession.jsonl")
if not os.path.exists(src):
    raise SystemExit(0)
rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
tr, te = [], []
for i, r in enumerate(rows):
    (te if i % 10 == 9 else tr).append(r)
for name, arr in [("longstory_multisession_train.jsonl", tr), ("longstory_multisession_test.jsonl", te)]:
    p = os.path.expanduser(f"~/LongTearmMemory/dataset/{name}")
    with open(p, "w", encoding="utf-8") as f:
        for r in arr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"Split complete: train={len(tr)}, test={len(te)}")
'
