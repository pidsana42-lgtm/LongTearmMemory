#!/bin/zsh
cd ~/LongTearmMemory/ops/v24_sc
NOV22="SEM_BX= L22_SILENCE=0 CONF_NINV=0 NEG_KAL=0 UL_FULL=0 NEARMISS_Q_P=0 NEG_KAL_WIDE=0"
for pair in "v28a 0.6" "v28b 0.4"; do
  tag=${pair%% *}; cn=${pair##* }
  MODAL_PROFILE=stoncap42 V24_TAG=$tag V24_INIT=v21a/unified_nested_L18_v21a_blank.pt V24_EXTRA="$NOV22 SLOT_CONV=0 SLOT_POS=0 CTX_NEVER=$cn" nohup modal run --detach modal_v24.py --steps 125 --accum 8 --every 50 > ../logs/modal_${tag}_client.log 2>&1 &
  sleep 90
done
