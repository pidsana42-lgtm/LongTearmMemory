# CPU-only Kaggle kernel: copy blank checkpoints from kernel outputs (v21a, v22a/b) to the PRIVATE HF repo Jommarn/ltm-ckpts,
# so Modal can pull them datacenter-to-datacenter. Aborts if the repo is not private. Token from Kaggle secret HF_TOKEN.
import glob, os, subprocess, sys
subprocess.run("pip install -q 'huggingface_hub>=0.30' 2>&1 | tail -1", shell=True)
try:
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as e:
    print("NO_SECRET", type(e).__name__, str(e)[:200]); sys.exit(0)
from huggingface_hub import HfApi
api = HfApi(token=tok); REPO = "Jommarn/ltm-ckpts"
info = api.repo_info(REPO)
print("repo private:", info.private, flush=True)
if not info.private:
    print("ABORT: repo is not private"); sys.exit(0)
files = sorted(glob.glob("/kaggle/input/**/v2[12][ab]/unified_nested_L18_v2*_blank.pt", recursive=True))
print("found", files, flush=True)
for f in files:
    tag = f.split("/")[-2]
    api.upload_file(path_or_fileobj=f, path_in_repo=f"{tag}/{os.path.basename(f)}", repo_id=REPO)
    print("UPLOADED", tag, os.path.getsize(f), flush=True)
print("SYNC_DONE", flush=True)
