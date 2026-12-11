#!/bin/bash
OUT=$2
python sibling_rows.py --base Qwen/Qwen2.5-0.5B --children children_heavy12.txt --blocks all --save-block all --save-dir out/sibapex_est --out out/sibapex_w
python sibling_eval.py --base Qwen/Qwen2.5-0.5B --it Qwen/Qwen2.5-0.5B-Instruct --est out/sibapex_est --label "heavy-12 per-tensor apex" --out $OUT
cat out/sibapex_w.md >> $OUT.md
