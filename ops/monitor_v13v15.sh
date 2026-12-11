#!/bin/bash
# v11 jobs on profile pidsana42-lgtm (v9big done; old monitor in monitor_v9big.sh)
cd ~/LongTearmMemory/ops
for pair in v13a:ap-iiHAOGJIVPb8LrTBC7owLR v13b:ap-Wj5QrPssbyFjGLFtDOz2x7 v15b:ap-VDkKadPEZfQMXaqMuwxlV9; do
  n=${pair%%:*}; id=${pair#*:}
  MODAL_PROFILE=pidsana42-lgtm timeout 40 modal app logs $id 2>&1 | grep -vE '^\s*$|█|Loading weights' > logs/${n}_last_fetch.log
  cat logs/${n}_last_fetch.log >> logs/${n}_raw.log
  grep -E '"step"|\[eval\]|EVAL_DONE|Traceback|Error|new best|CHECK|fork|setup' logs/${n}_raw.log | awk '!seen[$0]++' > logs/${n}_key.log
  echo "-- $n (OOM skips this fetch: $(grep -c 'OOM skip' logs/${n}_last_fetch.log))"; tail -3 logs/${n}_key.log | cut -c1-300
done; MODAL_PROFILE=pidsana42-lgtm modal app list 2>&1 | grep -E 'ltm-'; date '+%m-%d %H:%M'
