#!/bin/bash
# usage: bash sibplus_job.sh --out out/NAME   (wrapper for modal_jobs.run)
OUT=$2
set -x
python sibling_plus.py --base Qwen/Qwen2.5-0.5B --children children_heavy12.txt --save-dir out/sibest --out out/sibplus_heavy12
python sibling_plus.py --base Qwen/Qwen2.5-0.5B --children children_kept26.txt --out out/sibplus_kept26
for e in median trim20 geomed apex_tensor wmedian_apex; do
  python sibling_eval.py --base Qwen/Qwen2.5-0.5B --it Qwen/Qwen2.5-0.5B-Instruct --est out/sibest/$e --label "heavy-12 $e" --out out/sibeval_$e
done
{ cat out/sibplus_heavy12.md; echo; cat out/sibplus_kept26.md; for e in median trim20 geomed apex_tensor wmedian_apex; do echo; echo "## eval $e"; cat out/sibeval_$e.md; done; } > $OUT.md
python - <<PY
import json,glob
d={f:json.load(open(f)) for f in glob.glob("out/sibplus_*.json")+glob.glob("out/sibeval_*.json")}
json.dump(d,open("$OUT.json","w"),indent=1)
PY
