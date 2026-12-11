#!/bin/zsh
cd ~/LongTearmMemory/ops/kaggle_feas
L=../logs/kaggle_feas.log
while pgrep -f "kaggle datasets create" >/dev/null; do sleep 20; done
echo "$(date '+%H:%M') upload finished: $(tail -c 300 ../logs/kaggle_ds_create.log | tr '\r' '\n' | tail -2)" >> $L
for i in {1..40}; do s=$(kaggle datasets status pornsirithabunsri/ltm-private-pkg 2>&1 | tail -1); echo "$(date '+%H:%M') ds status: $s" >> $L; [[ "$s" == *ready* ]] && break; sleep 30; done
kaggle kernels push -p . --accelerator NvidiaTeslaT4 >> $L 2>&1
echo "$(date '+%H:%M') pushed" >> $L
