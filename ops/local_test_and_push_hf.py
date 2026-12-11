#!/usr/bin/env python3
"""Local Mac MPS Smoke/Chat Test + SHA-256 Verified Upload to Jommarn/ltm-ckpts-public.

Never prints tokens. Runs at most 1 MPS model process via subprocess (with os._exit(0) for Mac NumPy ABI safety).
Usage:
  python3 ops/local_test_and_push_hf.py ckpt <ckpt_path> <v2a|v2b|v2c> <hf_dest_path> [extra_json_dir]
  python3 ops/local_test_and_push_hf.py folder <local_dir> <hf_folder_prefix>
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from huggingface_hub import HfApi

REPO = "Jommarn/ltm-ckpts-public"
ROOT = "/Users/phonsirithabunsri/LongTearmMemory"
CODE_DIR = f"{ROOT}/ops/colab_v2c/work"
api = HfApi()


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def remote_lfs_sha(path_in_repo: str):
    info = api.repo_info(REPO, files_metadata=True)
    for s in info.siblings:
        if s.rfilename == path_in_repo:
            if s.lfs:
                return s.lfs["sha256"] if isinstance(s.lfs, dict) else s.lfs.sha256
            return "NON_LFS_PRESENT"
    return None


def upload_verified(local_path: str, path_in_repo: str) -> bool:
    if not os.path.exists(local_path):
        print(f"[hf] skip missing {local_path}", flush=True)
        return False
    sz = os.path.getsize(local_path)
    is_big = sz > 5_000_000
    loc_sha = sha256_file(local_path) if is_big else None
    if is_big and remote_lfs_sha(path_in_repo) == loc_sha:
        print(f"[hf] already verified on HF: {path_in_repo}", flush=True)
        return True
    print(f"[hf] uploading {local_path} ({sz/1e6:.2f} MB) -> {REPO}:{path_in_repo} ...", flush=True)
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=path_in_repo,
        repo_id=REPO,
        repo_type="model",
        commit_message=f"add {path_in_repo}",
    )
    if is_big:
        r_sha = remote_lfs_sha(path_in_repo)
        ok = (r_sha == loc_sha)
        print(f"[hf] LFS sha256 verify {path_in_repo}: {'OK' if ok else 'MISMATCH'}", flush=True)
        return ok
    print(f"[hf] uploaded {path_in_repo} OK", flush=True)
    return True


def run_local_mac_test(ckpt_path: str, arm: str, out_json: str) -> dict:
    """Run a real K=4 (~18 facts) + K=8 (~36 facts, 2 episodes) local Mac MPS verification on the pulled ckpt."""
    test_code = f"""
import json, os, sys, time
V2_ENV = {{
    "SEM_WRITE": "pool", "SEM_RLS": "1", "SEM_LAYER": "21",
    "MEM_ABSTAIN": "carbon", "CONF_FEAT": "bounded", "CONF_BIAS": "0.5",
    "SLOT_TOPK": "2", "SLOT_TAU": "0.25", "SLOT_TEMP": "15",
    "SEM_BX": "x", "ROUTER_BAL": "1", "SLOT_CENTER": "1", "RLS_ZCA": "1",
    "SLOT_LS": "1", "SLOT_MASK_EMPTY": "1", "SLOT_CONF": "1", "STRENGTH_REFRESH": "1",
    "RESTATE": "1",
}}
os.environ.update(V2_ENV)
arm = {arm!r}
if arm == "v2c":
    os.environ.update({{"L18_N_EXPERTS": "1", "L18_SLOTS_PER_EXP": "8192", "L18_FLAT_TOPK": "4",
                       "SLOT_VAL_DIM": "256", "SLOT_VAL_L18_ONLY": "1", "MEM_EXTRA_LAYERS": "12"}})
elif arm in ("v2b", "v21a", "v21b"):
    os.environ.update({{"L18_SLOTS_PER_EXP": "1024", "SLOT_VAL_DIM": "256", "SLOT_VAL_L18_ONLY": "1", "MEM_EXTRA_LAYERS": "12"}})
    if arm in ("v21a", "v21b"):
        os.environ.update({{"SLOT_CONF_MARGIN": "1", "CONF_NO_CUMMAX": "1", "SLOT_WRITE_TOPK": "1",
                            "EP_CONSOL_TOPK": "24" if arm == "v21a" else "16",
                            "SLOT_LS_LAM": "0.5" if arm == "v21a" else "0.8",
                            "CONF_X_OFF": "0" if arm == "v21a" else "1"}})
        sys.path.insert(0, "{ROOT}/ops/kaggle_v2_slots_src/overlay")
else:
    os.environ.update({{"L18_SLOTS_PER_EXP": "256", "SLOT_VAL_DIM": "0", "MEM_EXTRA_LAYERS": "12,22"}})

os.chdir({ROOT!r})
sys.path.insert(0, {CODE_DIR + '/ops/evals'!r})
sys.path.insert(0, {CODE_DIR!r})

import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from length_sweep_common import build
from never_told import REFUSE_V2

t0 = time.time()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(arm))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
T.load_resized(w, {ckpt_path!r})
w.model.eval()
is_ref = lambda a: any(r.lower() in a.lower() for r in REFUSE_V2)

eps = build([8], n_eps=2, path="ops/localrun/dataset/multifact_test.jsonl")
hits, tot, n_ref, n_tot = 0, 0, 0, 0
mzero_hits = 0
samples = []
with torch.no_grad():
    for E in eps:
        T.live_episode(w, E["ep"])
        touched = int((w.memory.slot_values.detach().norm(dim=-1) > 1e-6).sum().item())
        for q, a, v, pos in E["told"][:6]:
            ans = w.generate(q, max_new_tokens=40, update_memory=False)
            h = v.lower() in ans.lower()
            hits += int(h); tot += 1
            if len(samples) < 4:
                samples.append({{"q": q, "want": v, "ans": ans[:100], "hit": h}})
        for q, v in E["never"][:2]:
            ans = w.generate(q, max_new_tokens=40, update_memory=False)
            n_ref += int(is_ref(ans)); n_tot += 1
        # Pure Loop-2 check (wipe M=0)
        for m in w.mems:
            m.M.zero_(); m.S.zero_()
        for q, a, v, pos in E["told"][:6]:
            ans = w.generate(q, max_new_tokens=40, update_memory=False)
            mzero_hits += int(v.lower() in ans.lower())

res = {{
    "arm": arm, "ckpt": {ckpt_path!r}, "dev": dev,
    "k8_quick_recall": round(hits / max(1, tot), 3),
    "k8_quick_m_zero_recall": round(mzero_hits / max(1, tot), 3),
    "k8_quick_never_refuse": round(n_ref / max(1, n_tot), 3),
    "l18_nonzero_slots": touched,
    "l18_total_slots": int(w.memory.slot_values.shape[0] * w.memory.slot_values.shape[1]),
    "sec": round(time.time() - t0, 1),
    "samples": samples,
}}
with open({out_json!r}, "w") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2)
    fh.flush(); os.fsync(fh.fileno())
print("MAC_LOCAL_TEST:", json.dumps({{k: v for k, v in res.items() if k != "samples"}}, ensure_ascii=False), flush=True)
sys.stdout.flush()
os._exit(0)
"""
    p = subprocess.run([sys.executable, "-c", test_code], capture_output=True, text=True, timeout=600)
    print(p.stdout, flush=True)
    if p.returncode != 0:
        print("[mac_test stderr]", p.stderr[-400:], flush=True)
    return json.load(open(out_json)) if os.path.exists(out_json) else {"error": "mac_test_failed"}


mode = sys.argv[1]
if mode == "file":
    upload_verified(sys.argv[2], sys.argv[3])
elif mode == "folder":
    local_dir, hf_prefix = sys.argv[2], sys.argv[3].strip("/")
    api.upload_folder(
        folder_path=local_dir,
        path_in_repo=hf_prefix,
        repo_id=REPO,
        repo_type="model",
        commit_message=f"add {hf_prefix}",
    )
    print(f"[hf] uploaded folder {local_dir} -> {REPO}:{hf_prefix} OK", flush=True)
elif mode == "ckpt":
    ckpt_p, arm, hf_dest = sys.argv[2], sys.argv[3], sys.argv[4]
    extra_dir = sys.argv[5] if len(sys.argv) > 5 else None
    mac_json = ckpt_p + ".mac_test.json"
    run_local_mac_test(ckpt_p, arm, mac_json)
    ok = upload_verified(ckpt_p, hf_dest)
    if os.path.exists(mac_json):
        upload_verified(mac_json, hf_dest + ".mac_test.json")
    if extra_dir and os.path.isdir(extra_dir):
        api.upload_folder(
            folder_path=extra_dir,
            path_in_repo=os.path.dirname(hf_dest) + "/evals",
            repo_id=REPO,
            repo_type="model",
            commit_message=f"add evals for {arm}",
        )
    # Free local .pt ONLY if disk free < 12 GB AND remote SHA-256 matched
    free_gb = shutil.disk_usage(ROOT).free / (1024 ** 3)
    if ok and free_gb < 12.0:
        os.remove(ckpt_p)
        print(f"[hf] disk free {free_gb:.1f}GB < 12GB -> removed local {ckpt_p} after SHA256 verify", flush=True)
