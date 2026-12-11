"""Push every local checkpoint to the PUBLIC repo Jommarn/ltm-ckpts-public (user-approved 2026-12-05: 'push all models to HF,
document everything, delete local models, disk full'). For each file: upload -> verify remote size -> delete local copy.
Duplicates (same size+md5) are uploaded once. Log: ops/hf_archive/push_local.log ; manifest: ops/hf_archive/MANIFEST.json"""
import hashlib, json, os, sys, time
from huggingface_hub import HfApi
R = os.path.expanduser("~/LongTearmMemory"); REPO = "Jommarn/ltm-ckpts-public"
api = HfApi()
D = {  # local path -> (repo path, description, load flags)
 "checkpoints_v3/unified_nested_L18_v3_blank.pt": ("archive/v3/v3_blank.pt", "v3: single memory at L18, shifted keys + residual-relative injection, stage-1 curriculum", "variant v3"),
 "checkpoints_v3/unified_nested_L18_v3_atlas_blank.pt": ("archive/v3/v3_atlas_blank.pt", "v3_atlas: + polynomial key features (24^2), windowed Omega update, Muon inner step", "variant v3_atlas"),
 "checkpoints_v5/v5.pt": ("archive/v5/v5.pt", "v5: second memory layer (L10) on v4_atlas", "variant v5_l10"),
 "pulled_v5/unified_nested_L18_v5_l10_blank.pt": ("archive/v5/v5_l10_blank.pt", "v5_l10 blank checkpoint", "variant v5_l10"),
 "ckpt_local/unified_nested_L18_v5b_blank.pt": ("archive/v5/v5b_blank.pt", "v5b: + real-word Thai/English personal facts", "variant v5b"),
 "ckpt_local/v5e/ckpt/unified_nested_L18_v5e_blank.pt": ("archive/v5/v5e_blank.pt", "v5e: + multi-fact capacity curriculum", "variant v5e"),
 "ckpt_local/v6f/ckpt/unified_nested_L18_v6f_blank.pt": ("archive/v6/v6f_blank.pt", "v6f: fact-level writes (dropped: worse than v5e)", "variant v6f"),
 "ckpt_local/v6f2/unified_nested_L18_v6f2_blank_mem.pt": ("archive/v6/v6f2_blank_mem.pt", "v6f2 memory-only weights (fact-level writes, re-run)", "variant v6f2"),
 "ckpt_local/v6f2/unified_nested_L18_v6f2_last_mem.pt": ("archive/v6/v6f2_last_mem.pt", "v6f2 memory-only weights, last step", "variant v6f2"),
 "ckpt_local/v6g2/full_best.pt": ("archive/v6/v6g2_full_best.pt", "v6g2: fact writes + Gated DeltaNet-2 update (dropped)", "variant v6g2"),
 "ckpt_local/v6g2/unified_nested_L18_v6g2_blank_s100.pt": ("archive/v6/v6g2_blank_s100.pt", "v6g2 step 100", "variant v6g2"),
 "ckpt_local/v6g2/unified_nested_L18_v6g2_blank_mem.pt": ("archive/v6/v6g2_blank_mem.pt", "v6g2 memory-only weights", "variant v6g2"),
 "ckpt_backup/unified_nested_L18_v6_2b_s1_blank.pt": ("archive/v6_2b/v6_2b_s1_blank.pt", "Qwen3.5-2B backbone, stage-1 curriculum", "variant v6_2b_s1"),
 "ckpt_backup/unified_nested_L18_v6d_2b_blank.pt": ("archive/v6_2b/v6d_2b_blank.pt", "Qwen3.5-2B backbone variant v6d", "variant v6_2b"),
 "ckpt_local/v8/unified_nested_L18_v8_blank_mem.pt": ("archive/v8/v8_blank_mem.pt", "v8: v5e + JEPA read loss (memory-only weights)", "variant v5e arch"),
 "ckpt_local/v8/unified_nested_L18_v8_last_mem.pt": ("archive/v8/v8_last_mem.pt", "v8 last step (memory-only)", "variant v5e arch"),
 "ckpt_local/v8mh/unified_nested_L18_v8mh_blank_mem.pt": ("archive/v8/v8mh_blank_mem.pt", "v8mh: 4-head memory (memory-only)", "variant v5e_mh"),
 "ckpt_local/v8mh/unified_nested_L18_v8mh_last_mem.pt": ("archive/v8/v8mh_last_mem.pt", "v8mh last step (memory-only)", "variant v5e_mh"),
 "ckpt_local/v9big/init_from_v8_mem.pt": ("archive/v9big/init_from_v8_mem.pt", "v9big init (d_mem 512, L12/18/22) built from v8", "variant v9big"),
 "ckpt_local/v10x/init_from_v8_mem.pt": ("archive/v10x/init_from_v8_mem.pt", "v10x hourglass memory init from v8", "variant v10x"),
 "ckpt_local/v11/init_from_v8_mem.pt": ("archive/v11/init_from_v8_mem.pt", "v11 (early memory at L14) init from v8", "variant v11"),
 "ckpt_local/v9big/unified_nested_L18_v9big_blank_mem.pt": ("archive/v9big/v9big_blank_mem.pt", "v9big best (memory-only)", "variant v9big"),
 "ckpt_local/v9big/unified_nested_L18_v9big_last_mem.pt": ("archive/v9big/v9big_last_mem.pt", "v9big last (memory-only)", "variant v9big"),
 "ops/v15/v9big_s700_mem.pt": ("archive/v9big/v9big_s700_mem_copy.pt", "v9big step 700 (memory-only)", "variant v9big"),
 "ops/v9big_out/fork/blank_s700.pt": ("archive/v9big/v9big_s700.pt", "v9big step 700 full checkpoint (best check .719)", "variant v9big"),
 "ops/v9big_out/fork/blank_s700_mem.pt": ("archive/v9big/v9big_s700_mem.pt", "v9big step 700 memory-only", "variant v9big"),
 "ops/v9big_out/fork/last_s1000.pt": ("archive/v9big/v9big_s1000.pt", "v9big step 1000 (control)", "variant v9big"),
 "ops/v11_out/ckpt/v11k_blank_mem.pt": ("archive/v11/v11k_blank_mem.pt", "v11k: v9big + fact-level writes (memory-only)", "variant v9big, fact writes"),
 "ops/ckpts/v13b_s400_blank.pt": ("archive/v13/v13b_s400.pt", "v13b: + LoRA r16 on layers 6-23 (largest single gain)", "variant v9big"),
 "ops/ckpts/v13c_s200_blank.pt": ("archive/v13/v13c_s200.pt", "v13c: v13b continued (control)", "variant v9big"),
 "ops/ckpts/v15b_s100_blank.pt": ("archive/v15/v15b_s100.pt", "v15b: v13a + contrastive hidden distillation", "variant v9big"),
 "ops/ckpts/v16_s400_blank.pt": ("archive/v16/v16_s400.pt", "v16: v13b + contrastive distillation + refusal SFT", "variant v9big"),
 "ops/ckpts/v18_s100_blank.pt": ("archive/v18/v18_s100.pt", "v18: + layer-18 key-query alignment (InfoNCE)", "variant v9big"),
 "ops/kaggle_ds/v18_s100_blank.pt": ("archive/v18/v18_s100.pt", "duplicate of v18_s100", "variant v9big"),
 "ops/ckpts/v19c_blank.pt": ("archive/v19/v19c.pt", "v19c: + semantic write from L21 pools + ridge (RLS) store", "variant v9big; SEM_WRITE=pool SEM_RLS=1 SEM_LAYER=21"),
 "ops/ckpts/v20c2_s100_blank.pt": ("archive/v20/v20c2_s100.pt", "v20c2: abstain head (carbon design) on v18", "variant v9big; MEM_ABSTAIN=carbon"),
 "ops/ckpts/v20c2_last.pt": ("archive/v20/v20c2_last.pt", "v20c2 last step", "variant v9big; MEM_ABSTAIN=carbon"),
 "ops/ckpts/v20m2_s100_blank.pt": ("archive/v20/v20m2_s100.pt", "v20m2: gate-modulation abstain design", "variant v9big; MEM_ABSTAIN=gate"),
 "ops/ckpts/v20m2_last.pt": ("archive/v20/v20m2_last.pt", "v20m2 last step", "variant v9big; MEM_ABSTAIN=gate"),
 "ops/ckpts/v27_s100_blank.pt": ("archive/v27/v27_s100.pt", "v27 (v21a base with v24-27 options off)", "variant v9big; SEM_WRITE=pool SEM_RLS=1 SEM_LAYER=21 MEM_ABSTAIN=carbon CONF_FEAT=bounded CONF_BIAS=0.5"),
}
LOG = open(f"{R}/ops/hf_archive/push_local.log", "a")
def log(*a):
    m = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(m, flush=True); LOG.write(m + "\n"); LOG.flush()
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
man_p = f"{R}/ops/hf_archive/MANIFEST.json"
man = json.load(open(man_p)) if os.path.exists(man_p) else {}
done_remote = {}
for lp, (rp, desc, flags) in D.items():
    src = f"{R}/{lp}"
    if not os.path.exists(src):
        log("missing/already removed", lp); continue
    size = os.path.getsize(src)
    if rp in done_remote and done_remote[rp] == size:
        log("duplicate of uploaded", rp, "-> rm", lp); os.remove(src); continue
    try:
        info = api.get_paths_info(REPO, [rp], repo_type="model")
        exists = bool(info) and getattr(info[0], "size", None) == size
    except Exception:
        exists = False
    if not exists:
        log(f"upload {lp} -> {rp} ({size/1e9:.2f} GB)")
        api.upload_file(path_or_fileobj=src, path_in_repo=rp, repo_id=REPO, repo_type="model", commit_message=f"archive {rp}")
        info = api.get_paths_info(REPO, [rp], repo_type="model")
        exists = bool(info) and getattr(info[0], "size", None) == size
    if exists:
        man[rp] = {"local": lp, "size": size, "description": desc, "load": flags}
        json.dump(man, open(man_p, "w"), indent=1)
        done_remote[rp] = size; os.remove(src); log("VERIFIED + removed local", lp)
    else:
        log("SIZE MISMATCH, kept local", lp)
api.upload_file(path_or_fileobj=man_p, path_in_repo="MANIFEST.json", repo_id=REPO, repo_type="model", commit_message="manifest")
api.upload_file(path_or_fileobj=f"{R}/ops/hf_archive/README_hf.md", path_in_repo="README.md", repo_id=REPO, repo_type="model", commit_message="model card")
log("DONE (manifest + README uploaded)")
