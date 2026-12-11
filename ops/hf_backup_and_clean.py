"""Upload each local ckpt to private HF Jommarn/ltm-ckpts, verify sha256 against HF LFS, then delete local copy.
Usage: python3 ops/hf_backup_and_clean.py [files...]  (default: all ops/ckpts/*.pt). Never prints tokens."""
import hashlib, os, sys, glob
from huggingface_hub import HfApi

REPO = "Jommarn/ltm-ckpts"
api = HfApi()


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
    assert api.repo_info(REPO).private, "REPO NOT PRIVATE - abort"
    name = os.path.basename(p)
    tag = name.split("_")[0]
    dest = f"{tag}/{name}"
    local = sha256(p)
    if remote_sha(dest) != local:
        print("upload", dest, os.path.getsize(p), flush=True)
        api.upload_file(path_or_fileobj=p, path_in_repo=dest, repo_id=REPO, repo_type="model",
                        commit_message=f"backup {name}")
    r = remote_sha(dest)
    if r == local:
        os.remove(p)
        print("VERIFIED+DELETED", dest, flush=True)
    else:
        print("MISMATCH keep local", dest, r, local, flush=True)
print("BACKUP_DONE", flush=True)
