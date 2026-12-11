#!/bin/zsh
cd ~/LongTearmMemory/ops/localrun
export USE_MPS=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 TOKENIZERS_PARALLELISM=false
python3 ~/LongTearmMemory/ops/evals/oracle_test.py ~/LongTearmMemory/ops/ckpts/v13b_s400_blank.pt v13b 25 ~/LongTearmMemory/ops/evals/oracle_v13b.json > ../logs/oracle_v13b.log 2>&1
python3 ~/LongTearmMemory/ops/evals/oracle_test.py ~/LongTearmMemory/ops/v9big_out/fork/blank_s700.pt v9big 25 ~/LongTearmMemory/ops/evals/oracle_v9big.json > ../logs/oracle_v9big.log 2>&1
echo done > ../logs/oracle_queue.done
