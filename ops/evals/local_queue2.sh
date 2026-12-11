#!/bin/zsh
# Control: v9big s700 re-eval on the SAME local MPS fp32 setup (rules out device/dtype effect on v13b gain). Waits for local_queue.sh.
cd ~/LongTearmMemory
export USE_MPS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 TOKENIZERS_PARALLELISM=false
L=ops/logs/local_queue.log
while pgrep -f "evals/local_queue.sh" >/dev/null; do sleep 60; done
echo "$(date '+%m-%d %H:%M') reeval start v9big s700 (control, local)" >> $L
(cd ops/localrun && python3 ~/LongTearmMemory/ops/evals/local_reeval.py ~/LongTearmMemory/ops/v9big_out/fork/blank_s700.pt v9big ~/LongTearmMemory/ops/evals/reeval_v9big_s700_local.json >> ../logs/local_reeval_run.log 2>&1)
echo "$(date '+%m-%d %H:%M') reeval done rc=$? $(grep '^\[' ops/logs/local_reeval_run.log | tail -1 | cut -c1-400)" >> $L
echo "$(date '+%m-%d %H:%M') queue2 done" >> $L
