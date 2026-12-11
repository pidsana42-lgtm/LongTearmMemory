#!/bin/zsh
source ~/LongTearmMemory/ops/logs/v30_env.sh
cd ~/LongTearmMemory/ops/v24_sc
for pair in "v30a V30A" "v30c V30C" "v30d V30D"; do
  tag=${pair%% *}; var=${pair##* }
  MODAL_PROFILE=stoncap42 V24_TAG=$tag V24_INIT=v21a/unified_nested_L18_v21a_blank.pt V24_EXTRA="${(P)var}" nohup modal run --detach modal_v24.py --steps 100 --accum 8 --every 50 > ../logs/modal_${tag}_client.log 2>&1 &
  echo "$(date '+%H:%M') launched $tag" >> ../events.log
  sleep 240
done
