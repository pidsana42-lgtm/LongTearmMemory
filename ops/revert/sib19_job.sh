#!/bin/bash
OUT=$2
python sibling_plus.py --base Qwen/Qwen2.5-0.5B --children children_heavy12.txt --out out/sp12
python sibling_plus.py --base Qwen/Qwen2.5-0.5B --children children_heavy19.txt --save-dir out/sp19est --out out/sp19
python sibling_rows.py --base Qwen/Qwen2.5-0.5B --children children_heavy19.txt --blocks all --out out/sr19
for e in median shorth50 shorth33; do
  python sibling_eval.py --base Qwen/Qwen2.5-0.5B --it Qwen/Qwen2.5-0.5B-Instruct --est out/sp19est/$e --label "heavy-19 $e" --out out/ev19_$e
done
{ echo "## heavy-12"; cat out/sp12.md; echo "## heavy-19"; cat out/sp19.md; cat out/sr19.md; for e in median shorth50 shorth33; do echo "## eval $e"; cat out/ev19_$e.md; done; } > $OUT.md
