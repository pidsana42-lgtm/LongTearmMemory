#!/bin/zsh
cd ~/LongTearmMemory
export USE_MPS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 TOKENIZERS_PARALLELISM=false
L=ops/logs/local_queue.log; C=ops/ckpts
log() { echo "$(date '+%m-%d %H:%M') $*" >> $L; }
log "queue3 start: download"
MODAL_PROFILE=jommarn2004 modal volume get ltm-v16 a1/unified_nested_L18_v16_blank.pt $C/v16_s400_blank.pt >> $L 2>&1
MODAL_PROFILE=jommarn2004 modal volume get ltm-v13c a1/unified_nested_L18_v13c_blank.pt $C/v13c_s200_blank.pt >> $L 2>&1
for p in "v16_s400 v16" "v13c_s200 v13c"; do
  set -- ${=p}
  out=ops/evals/never_told_$1.json
  [ -s $out ] && continue
  log "never_told start $1"
  python3 ops/evals/never_told.py $C/$1_blank.pt $2 60 $out >> ops/logs/never_told_run.log 2>&1
  log "never_told done $1 rc=$? $(tail -1 ops/logs/never_told_run.log | cut -c1-300)"
done
log "queue3 done"
