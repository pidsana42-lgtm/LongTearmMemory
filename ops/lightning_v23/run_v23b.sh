#!/bin/bash
# Lightning L4: v23b (Carbon a9) from v21a s250 blank. Live log: ~/v23b/run.log
cd ~ && mkdir -p ltm v23b && tar xzf ltm_code_v23.tgz -C ltm
PY=/home/zeus/miniconda3/envs/cloudspace/bin/python; $PY -m pip install -q 'transformers>=5' accelerate flash-linear-attention 2>&1 | tail -2
cd ltm
export LORA_RANK=16 LORA_LR=1e-4 LORA_START=6 CTX_KALIGN=0.3 CTX_KD=0 LAM_JEPA=0.5 MEM_CKPT=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
 SEM_LAYER=21 SEM_WRITE=pool SEM_RLS=1 SEM_BX=x MEM_ABSTAIN=carbon L22_SILENCE=1 CONF_LR=2e-2 CONF_BIAS=0.5 CONF_FEAT=bounded CONF_NINV=1 \
 NEG_KAL=1 CTX_NEVER=0.4 HARD_NEG=0.5 NEARMISS_Q_P=0.7 NEARMISS_P=0 PF_LOSS=1 UL_FULL=1 NEVER_W=3 NEVER_HINGE_OFF=1 NT_CHECK=20 \
 ROUTER_BAL=1 SLOT_LS=1 SLOT_TOPK=2 SLOT_TAU=0.25 SLOT_TEMP=15 YMED_READ=0.5 SLOTK_ORTHO=2.0 SLOT_LS_LAM=0.20
$PY - <<'PY' > ~/v23b/run.log 2>&1
import os, sys
sys.path.insert(0, os.getcwd())
from train_v4 import train_v4
out = os.path.expanduser("~/v23b")
train_v4("v23b", init_ckpt=os.path.expanduser("~/v21a_blank.pt"), out_dir=out, steps=250, eval_every=100, accum=8, lr=1.5e-4,
         log_path=f"{out}/train_log.json", mix_general=0.15, mix_personal=0.12, mix_assistant=0.05, mix_multifact=0.45,
         multifact_train="dataset/multifact_train_nearmiss.jsonl", multifact_test="dataset/multifact_test.jsonl",
         mix_mnc=0.25, mnc_train="dataset/mnc_train.jsonl", mnc_test="dataset/mnc_test.jsonl", mnc_n=24,
         check_n=8, chat_n=6, fusion_n=8, first_check=False, curriculum=False, lora_rank=16, lora_lr=1e-4, progress_every=25)
PY
echo "EXIT $?" >> ~/v23b/run.log
