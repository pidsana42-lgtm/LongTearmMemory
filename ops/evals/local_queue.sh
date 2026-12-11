#!/bin/zsh
# Runs local evals ONE AT A TIME on MPS (swap_guard.sh kills ops/evals/ jobs if swap > 18GB).
# Waits for checkpoint downloads first. Log: ops/logs/local_queue.log
cd ~/LongTearmMemory
export USE_MPS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 TOKENIZERS_PARALLELISM=false
L=ops/logs/local_queue.log
C=ops/ckpts
log() { echo "$(date '+%m-%d %H:%M') $*" >> $L; }
wait_file() { while [ ! -s "$1" ] || pgrep -f "modal volume get" >/dev/null; do sleep 30; done; }
nt() { # ckpt variant out
  [ -s "$3" ] && { log "skip $3 (exists)"; return; }
  wait_file "$1"; log "never_told start $1"
  python3 ops/evals/never_told.py "$1" "$2" 60 "$3" >> ops/logs/never_told_run.log 2>&1
  log "never_told done rc=$? $(tail -1 ops/logs/never_told_run.log | cut -c1-250)"
}
re() { # ckpt variant out
  [ -s "$3" ] && grep -q mnc_all "$3" && { log "skip $3 (exists)"; return; }
  wait_file "$1"; log "reeval start $1"
  (cd ops/localrun && python3 ~/LongTearmMemory/ops/evals/local_reeval.py ~/LongTearmMemory/$1 "$2" ~/LongTearmMemory/$3 >> ../logs/local_reeval_run.log 2>&1)
  log "reeval done rc=$? $(grep '^\[' ops/logs/local_reeval_run.log | tail -1 | cut -c1-400)"
}
log "queue start"
nt $C/v13b_s400_blank.pt v13b ops/evals/never_told_v13b_s400.json
nt $C/v15b_s100_blank.pt v15b ops/evals/never_told_v15b_s100.json
nt $C/v13a_s100_blank.pt v13a ops/evals/never_told_v13a_s100.json
re $C/v13b_s400_blank.pt v13b ops/evals/reeval_v13b_s400.json
re $C/v15b_s100_blank.pt v15b ops/evals/reeval_v15b_s100.json
log "queue done"
