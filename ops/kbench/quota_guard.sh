#!/bin/zsh
# stop near-miss generation if Kaggle daily AI spend exceeds $8.50 (keep ~$1.5 for evaluation tonight)
while pgrep -f gen_nearmiss.py >/dev/null; do
  u=$(kaggle benchmarks quota 2>/dev/null | awk '/Daily/{gsub("\\$","",$2); print $2}')
  echo "$(date '+%H:%M') used=$u rows=$(wc -l < ~/LongTearmMemory/dataset/multifact_train_nearmiss.jsonl)" >> ~/LongTearmMemory/ops/logs/quota_guard.log
  if [ -n "$u" ] && [ $(echo "$u > 8.5" | bc) -eq 1 ]; then pkill -f gen_nearmiss.py; echo "$(date '+%H:%M') STOPPED at \$$u" >> ~/LongTearmMemory/ops/logs/quota_guard.log; fi
  sleep 60
done
