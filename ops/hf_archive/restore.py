"""Restore checkpoints from HF (Jommarn/ltm-ckpts-public) back to their ORIGINAL local paths, using MANIFEST.json.
Usage:  python3 ops/hf_archive/restore.py            # list what can be restored
        python3 ops/hf_archive/restore.py v13 v18    # restore files whose repo path or local path contains 'v13' or 'v18'
        python3 ops/hf_archive/restore.py --all      # restore everything (~45 GB, check disk first)
Paper checkpoints from the studio are not in MANIFEST.json; get them directly, e.g.
        hf download Jommarn/ltm-ckpts-public v31b/v31b_s100.pt --local-dir ops/ckpts"""
import json, os, shutil, sys
from huggingface_hub import hf_hub_download
R = os.path.expanduser("~/LongTearmMemory"); REPO = "Jommarn/ltm-ckpts-public"
man_p = f"{R}/ops/hf_archive/MANIFEST.json"
if not os.path.exists(man_p):
    man_p = hf_hub_download(REPO, "MANIFEST.json")
man = json.load(open(man_p))
keys = sys.argv[1:]
if not keys:
    for rp, m in sorted(man.items()):
        print(f"{m['size']/1e9:5.2f} GB  {rp:40s} <- {m['local']}  | {m['description']} | {m['load']}")
    sys.exit(0)
sel = [(rp, m) for rp, m in man.items() if "--all" in keys or any(k in rp or k in m["local"] for k in keys)]
need = sum(m["size"] for _, m in sel); free = shutil.disk_usage(R).free
print(f"restoring {len(sel)} files, {need/1e9:.1f} GB (free {free/1e9:.1f} GB)")
if need > free - 2e9:
    sys.exit("not enough disk space")
for rp, m in sel:
    dst = os.path.join(R, m["local"]); os.makedirs(os.path.dirname(dst), exist_ok=True)
    p = hf_hub_download(REPO, rp, local_dir=os.path.join(R, "ops/hf_archive/_dl"))
    shutil.move(p, dst); print("restored", dst)
