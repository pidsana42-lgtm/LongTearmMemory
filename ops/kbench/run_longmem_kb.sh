#!/bin/zsh
# resumable LongMem generation with Kaggle Benchmarks credits: refresh the 1-h proxy token each round, stop at $9/day
cd ~/LongTearmMemory/ops/kbench
export LM_MODEL=${LM_MODEL:-google/gemini-3.1-flash-lite-preview}
for r in $(seq 1 40); do
  u=$(kaggle benchmarks quota 2>/dev/null | awk '/Daily/{gsub("\\$","",$2); print $2}')
  echo "$(date '+%H:%M') round $r used=\$$u users=$(wc -l < ~/LongTearmMemory/dataset/longmem_test.jsonl 2>/dev/null)"
  if [ -n "$u" ] && [ $(echo "$u > 9.0" | bc) -eq 1 ]; then echo "QUOTA_STOP"; break; fi
  echo Y | kaggle benchmarks auth >/dev/null 2>&1
  timeout 2400 python3 -c "exec(open('gen_longmem_kb.py').read())" 2>&1 | grep -E "^user|^DONE|Error" | tail -3
  [ $(wc -l < ~/LongTearmMemory/dataset/longmem_test.jsonl) -ge 100 ] && { echo ALL_DONE; break; }
done
