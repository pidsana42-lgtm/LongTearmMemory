#!/bin/bash
# Kill local LongTearmMemory ML jobs if swap use exceeds LIMIT_MB (user rule: never more than 20 GB swap).
LIMIT_MB=${LIMIT_MB:-18000}
LOG=~/LongTearmMemory/ops/logs/swap_guard.log
while true; do
  used=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/' | cut -d. -f1)
  if [ "$used" -gt "$LIMIT_MB" ]; then
    echo "$(date '+%m-%d %H:%M:%S') swap ${used}M > ${LIMIT_MB}M -> killing local ML jobs" >> $LOG
    pkill -f 'ops/evals/|ops/v14/|ops/v15/|probe_|smoke_|ablate_' 
  fi
  sleep 20
done
