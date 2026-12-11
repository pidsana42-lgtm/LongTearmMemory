"""Run ON THE LIGHTNING STUDIO by the user, after `huggingface-cli login` there (token never leaves the studio).
1) uploads the paper checkpoint set to the PUBLIC repo Jommarn/ltm-ckpts-public (user-approved 2026-12-05),
2) verifies each upload by remote size, 3) deletes every checkpoint from the studio volume (paper set only after a
verified upload; v21a is already in the public repo), 4) stops the studio.  Usage: python push_public_and_clean.py [--dry]"""
import glob, os, sys
from huggingface_hub import HfApi
DRY = "--dry" in sys.argv
R = "/teamspace/studios/this_studio"
REPO = "Jommarn/ltm-ckpts-public"
PAPER = {  # local path -> path in the repo
    f"{R}/runs/v30e/v30e_s50_blank.pt": "v30e/v30e_s50.pt",
    f"{R}/runs/v30f/v30f_s50_blank.pt": "v30f/v30f_s50.pt",
    f"{R}/runs/v30g/v30g_s100_last.pt": "v30g/v30g_s100.pt",
    f"{R}/runs/v31a/v31a_head.pt": "v31a/v31a_head_seed7.pt",
    f"{R}/runs/v31a/v31a_seed11.pt": "v31a/v31a_head_seed11.pt",
    f"{R}/runs/v31a/v31a_seed12.pt": "v31a/v31a_head_seed12.pt",
    f"{R}/runs/v31b/a1/unified_nested_L18_v41b_last.pt": "v31b/v31b_s100.pt",
    f"{R}/runs/v32a/a1/unified_nested_L18_v42a_last.pt": "v32a/v32a_s100.pt",
}
api = HfApi()
print("logged in as", api.whoami()["name"])
ok = set()
for src, dst in PAPER.items():
    if not os.path.exists(src):
        print("MISSING (skip)", src); continue
    size = os.path.getsize(src)
    print(f"upload {src} -> {REPO}/{dst} ({size/2**30:.2f} GiB)", flush=True)
    if not DRY:
        api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=REPO, repo_type="model",
                        commit_message=f"add {dst} (paper checkpoint)")
        info = api.get_paths_info(REPO, [dst], repo_type="model")
        if info and getattr(info[0], "size", None) == size:
            ok.add(os.path.realpath(src)); print("  VERIFIED", dst, flush=True)
        else:
            print("  SIZE MISMATCH -> not deleting", dst, flush=True)
# every other checkpoint on the volume -> studio/<relative path>
import json
man = {}
seen = {os.path.realpath(p) for p in PAPER if os.path.exists(p)}
for f in sorted(set(glob.glob(f"{R}/runs/**/*.pt", recursive=True) + glob.glob(f"{R}/init/**/*.pt", recursive=True))):
    real = os.path.realpath(f)
    if os.path.islink(f) or real in seen or "/init/v21a/" in real:
        continue
    seen.add(real); rel = os.path.relpath(real, R); dst = "studio/" + rel; size = os.path.getsize(real)
    print(f"upload {rel} -> {dst} ({size/2**30:.2f} GiB)", flush=True)
    if not DRY:
        api.upload_file(path_or_fileobj=real, path_in_repo=dst, repo_id=REPO, repo_type="model", commit_message=f"archive {dst}")
        info = api.get_paths_info(REPO, [dst], repo_type="model")
        if info and getattr(info[0], "size", None) == size:
            ok.add(real); man[dst] = {"studio_path": rel, "size": size}; print("  VERIFIED", dst, flush=True)
        else:
            print("  SIZE MISMATCH -> not deleting", dst, flush=True)
for src, dst in PAPER.items():
    if os.path.realpath(src) in ok:
        man[dst] = {"studio_path": os.path.relpath(os.path.realpath(src), R), "size": os.path.getsize(src)}
if not DRY and man:
    json.dump(man, open("/tmp/STUDIO_MANIFEST.json", "w"), indent=1)
    api.upload_file(path_or_fileobj="/tmp/STUDIO_MANIFEST.json", path_in_repo="STUDIO_MANIFEST.json", repo_id=REPO, repo_type="model", commit_message="studio manifest")
paper_real = {os.path.realpath(p) for p in PAPER if os.path.exists(p)}
for f in sorted(set(glob.glob(f"{R}/runs/**/*.pt", recursive=True) + glob.glob(f"{R}/init/**/*.pt", recursive=True))):
    real = os.path.realpath(f)
    if os.path.islink(f):
        print("rm link", f); DRY or os.remove(f); continue
    if real not in ok and "/init/v21a/" not in real:
        print("KEEP (upload not verified)", f); continue
    print("rm", f, f"{os.path.getsize(f)/2**30:.2f} GiB"); DRY or os.remove(f)
if not DRY and all(os.path.realpath(f) in ok or "/init/v21a/" in os.path.realpath(f) or os.path.islink(f) for f in set(glob.glob(f"{R}/runs/**/*.pt", recursive=True))):
    print("all checkpoints verified and removed; stopping studio")
    from lightning_sdk import Studio; Studio().stop()
else:
    print("not stopping: dry run or some uploads not verified")
