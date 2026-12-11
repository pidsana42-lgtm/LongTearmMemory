#!/bin/zsh
while [ ! -f ~/LongTearmMemory/ops/logs/oracle_queue.done ]; do sleep 30; done
cd ~/LongTearmMemory/ops/localrun
export USE_MPS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 TOKENIZERS_PARALLELISM=false RIDGE_LAMS=0.01,0.1,1
python3 ~/LongTearmMemory/ops/evals/ridge_write_test.py ~/LongTearmMemory/ops/ckpts/v13b_s400_blank.pt v13b 25 ~/LongTearmMemory/ops/evals/ridge_v13b.json > ../logs/ridge_v13b.log 2>&1
echo done > ../logs/ridge_queue.done
