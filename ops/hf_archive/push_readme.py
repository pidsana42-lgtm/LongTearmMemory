from huggingface_hub import HfApi
import os
HfApi().upload_file(path_or_fileobj=os.path.expanduser("~/LongTearmMemory/ops/hf_archive/README_hf.md"), path_in_repo="README.md",
                    repo_id="Jommarn/ltm-ckpts-public", repo_type="model", commit_message="add Zenodo DOI")
print("README updated")
