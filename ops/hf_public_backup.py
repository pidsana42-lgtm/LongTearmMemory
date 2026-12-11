"""Upload local ckpts to PUBLIC HF repo Jommarn/ltm-ckpts-public (user explicitly requested public on 2026-12-04
because private storage is full), verify sha256 vs HF LFS, then delete local copy. Private repo untouched. Never prints tokens.
Usage: python3 ops/hf_public_backup.py [files...]  (default: all ops/ckpts/*.pt)"""
import hashlib, os, sys, glob
from huggingface_hub import HfApi

REPO = "Jommarn/ltm-ckpts-public"
api = HfApi()
api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def remote_sha(path_in_repo):
    info = api.repo_info(REPO, files_metadata=True)
    for s in info.siblings:
        if s.rfilename == path_in_repo and s.lfs:
            return s.lfs["sha256"] if isinstance(s.lfs, dict) else s.lfs.sha256
    return None


files = sys.argv[1:] or sorted(glob.glob(os.path.expanduser("~/LongTearmMemory/ops/ckpts/*.pt")))
for p in files:
    name = os.path.basename(p)
    dest = f"{name.split('_')[0]}/{name}"
    local = sha256(p)
    try:
        if remote_sha(dest) != local:
            print("upload", dest, os.path.getsize(p), flush=True)
            api.upload_file(path_or_fileobj=p, path_in_repo=dest, repo_id=REPO, repo_type="model",
                            commit_message=f"add {name}")
        r = remote_sha(dest)
    except Exception as e:
        print("ERROR keep local", dest, type(e).__name__, str(e)[:200], flush=True)
        continue
    if r == local:
        os.remove(p)
        print("VERIFIED+DELETED", dest, flush=True)
    else:
        print("MISMATCH keep local", dest, flush=True)
print("PUBLIC_DONE", flush=True)
