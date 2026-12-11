#!/bin/bash
# v16 + v13c on profile jommarn2004 (old: monitor_v13v15.sh)
cd ~/LongTearmMemory/ops
for pair in v18:ap-qo5aFp9nnzCj4e0kYCJQtA v20c2:ap-uu1WuqPjE9vnEhs6isjLrH v20m2:ap-LtqHuEU6vAFovsc8xcIS4t; do
  n=${pair%%:*}; id=${pair#*:}
  MODAL_PROFILE=jommarn2004 timeout 40 modal app logs $id 2>&1 | grep -vE '^\s*$|█|Loading weights' > logs/${n}_last_fetch.log
  cat logs/${n}_last_fetch.log >> logs/${n}_raw.log
  grep -E '"step"|\[eval\]|EVAL_DONE|Traceback|Error|new best|CHECK|fork|setup' logs/${n}_raw.log | awk '!seen[$0]++' > logs/${n}_key.log
  echo "-- $n (OOM skips this fetch: $(grep -c 'OOM skip' logs/${n}_last_fetch.log))"; tail -3 logs/${n}_key.log | cut -c1-300
done; MODAL_PROFILE=jommarn2004 modal app list 2>&1 | grep -E 'ltm-'; date '+%m-%d %H:%M'
