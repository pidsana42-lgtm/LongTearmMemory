#!/bin/bash
OUT=$2
python sibling_func.py --base Qwen/Qwen2.5-0.5B --it Qwen/Qwen2.5-0.5B-Instruct --children children_heavy12.txt --save-dir out/sibfunc_est --out out/sibfunc_w || exit 1
python sibling_eval.py --base Qwen/Qwen2.5-0.5B --it Qwen/Qwen2.5-0.5B-Instruct --est out/sibfunc_est --label "heavy-12 function-space apex" --out $OUT
cat out/sibfunc_w.md >> $OUT.md
