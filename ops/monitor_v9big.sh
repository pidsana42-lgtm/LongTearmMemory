#!/bin/zsh
# Pull Modal logs into ops/logs (durable, survives reboot)
export MODAL_PROFILE=pratheep-crypto
cd ~/LongTearmMemory/ops
for pair in v9big:ap-KuO1cpDP6L8Wtly4ZN6RKi v10x:ap-mOOCouG3g5bzuT2Dzr5RAV; do
  n=${pair%%:*}; id=${pair#*:}
  timeout 40 modal app logs $id 2>&1 | grep -vE '^\s*$' >> logs/${n}_raw.log
  grep -E '"step"|\[eval\]|EVAL_DONE|Traceback|Error|new best|CHECK' logs/${n}_raw.log | awk '!seen[$0]++' > logs/${n}_key.log
  echo "-- $n ($(grep -c 'OOM skip' logs/${n}_raw.log) OOM skips)"; tail -3 logs/${n}_key.log | cut -c1-300
done
modal app list 2>&1 | grep -E 'ltm-' | grep deployed
date '+%m-%d %H:%M'
