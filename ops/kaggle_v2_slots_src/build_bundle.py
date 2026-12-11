#!/usr/bin/env python3
"""Build self-contained Kaggle runner script ops/kaggle_v2_slots/run_v2_slots.py by embedding overlay/ as lzma+base64."""
import base64
import io
import os
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
OVERLAY = os.path.join(HERE, "overlay")

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz") as tf:
    for root, dirs, files in os.walk(OVERLAY):
        dirs[:] = [d for d in sorted(dirs) if d != "__pycache__"]
        for fn in sorted(files):
            if fn.endswith((".pyc", ".DS_Store")):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, OVERLAY)
            tf.add(full, arcname=rel)

b64 = base64.b64encode(buf.getvalue()).decode("ascii")
lines = [b64[i:i + 120] for i in range(0, len(b64), 120)]
b64_block = "\n".join(lines)

TEMPLATE = f'''#!/usr/bin/env python3
"""Kaggle T4x2 Master Job: Stage S0 (Paper 1 Evals) + Stage 2 (v2 Calibrate) + Stage 3 (v2a vs v2b Train) + Stage 4 (Gate Eval).

- Arm A (v2a, GPU0): Centered Spherical K-Means (2,048 slots x 3 layers) + SEM_BX=x + SLOT_LS=1 + Joint RLS ZCA + M-handoff (43.0 MiB)
- Arm B (v2b, GPU1): Budget Reallocation B0+B1 — 8,192 x 256d SVD-compressed slots at L18 + 2,048 at L12, L22 dropped (30.5 MiB)
"""
import base64
import glob
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

T0 = time.time()
OVERLAY_B64 = """
{b64_block}
"""


def log(msg: str) -> None:
    print(f"[{{(time.time() - T0) / 60:6.1f}}m] {{msg}}", flush=True)


# ------------------------------------------------------------------ Stage 0: Setup & HF Checkpoints
log("Stage 0: locating ltm_code.tgz & installing packages...")
code_matches = (
    glob.glob("/kaggle/input/**/ltm-private-code/**/ltm_code.tgz", recursive=True)
    or glob.glob("/kaggle/input/**/ltm_code.tgz", recursive=True)
)
assert code_matches, "ltm_code.tgz not found in /kaggle/input!"
code_tgz = code_matches[0]

LTM_DIR = "/tmp/ltm"
os.makedirs(LTM_DIR, exist_ok=True)
subprocess.run(f"tar xzf {{code_tgz}} -C {{LTM_DIR}}", shell=True, check=True)

raw_xz = base64.b64decode(OVERLAY_B64.strip())
with tarfile.open(fileobj=io.BytesIO(raw_xz), mode="r:xz") as tf:
    tf.extractall(LTM_DIR)
log(f"Unpacked ltm_code.tgz + v2 overlay ({{len(raw_xz)//1024}} KB xz) into {{LTM_DIR}}")

subprocess.run(
    "pip install -q 'transformers>=5' accelerate huggingface_hub 2>&1 | tail -5",
    shell=True,
    check=False,
)

import torch  # noqa: E402
n_gpus = torch.cuda.device_count()
gpu0 = "0"
gpu1 = "1" if n_gpus >= 2 else "0"
parallel_ok = n_gpus >= 2
log(f"CUDA devices={{n_gpus}} ({{[torch.cuda.get_device_name(i) for i in range(n_gpus)]}}), parallel={{parallel_ok}}")

from huggingface_hub import hf_hub_download  # noqa: E402
TMP_CK = "/tmp/hf_ckpts"
os.makedirs(TMP_CK, exist_ok=True)
log("Downloading v2b/v2b_s160_best.pt from Jommarn/ltm-ckpts-public for v2.1 warm-start...")
ck_v2b = hf_hub_download("Jommarn/ltm-ckpts-public", "v2b/v2b_s160_best.pt", local_dir=TMP_CK)
log(f"Downloaded warm-start ckpt: v2b={{os.path.getsize(ck_v2b)/1e9:.2f}}GB")


def run_pair(jobs_spec, stage_name: str, poll_sec: int = 180):
    """jobs_spec: list of (name, gpu_id, cmd_list, env_dict, log_file). Runs parallel if n_gpus>=2 else sequential."""
    if not parallel_ok:
        for name, gid, cmd, env, lf in jobs_spec:
            log(f"{{stage_name}}: starting {{name}} sequentially on GPU {{gid}}...")
            with open(lf, "w") as out_f:
                p = subprocess.run(cmd, cwd=LTM_DIR, env={{**os.environ, **env, "CUDA_VISIBLE_DEVICES": gid}},
                                   stdout=out_f, stderr=subprocess.STDOUT)
            log(f"{{stage_name}}: {{name}} finished rc={{p.returncode}}")
        return

    procs = {{}}
    files = {{}}
    for name, gid, cmd, env, lf in jobs_spec:
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        fh = open(lf, "w")
        files[name] = (fh, lf)
        procs[name] = subprocess.Popen(
            cmd, cwd=LTM_DIR, env={{**os.environ, **env, "CUDA_VISIBLE_DEVICES": gid}},
            stdout=fh, stderr=subprocess.STDOUT,
        )
        log(f"{{stage_name}}: launched {{name}} on GPU {{gid}} -> {{lf}}")

    while any(p.poll() is None for p in procs.values()):
        time.sleep(poll_sec)
        for name, p in procs.items():
            _, lf = files[name]
            lines_l = open(lf).read().splitlines() if os.path.exists(lf) else []
            tail = lines_l[-1][:180] if lines_l else "-"
            ooms = sum("OOM skip" in x for x in lines_l)
            log(f"[{{stage_name}} heartbeat] {{name}} (running={{p.poll() is None}}, oom={{ooms}}): {{tail}}")

    for name, (fh, lf) in files.items():
        fh.close()
        rc = procs[name].returncode
        log(f"{{stage_name}}: {{name}} exited rc={{rc}}")
        if rc != 0 and os.path.exists(lf):
            err_tail = "\\n".join(open(lf).read().splitlines()[-25:])
            print(f"--- ERROR TAIL ({{name}}) ---\\n{{err_tail}}\\n---", flush=True)


# ------------------------------------------------------------------ Stage 3: v2.1 Warm-Start Training (T4x2, 160 more steps from v2b_s160)
RUNNER_PY = "/tmp/runner_v2.py"
open(RUNNER_PY, "w").write("""import os, sys
os.chdir("/tmp/ltm"); sys.path.insert(0, "/tmp/ltm")
arm, steps, ck = sys.argv[1], int(sys.argv[2]), sys.argv[3]
from train_v4 import train_v4
out = f"/kaggle/working/{{arm}}"
mf_tr = "dataset/multifact_train_v8_nearmiss.jsonl" if os.path.exists("dataset/multifact_train_v8_nearmiss.jsonl") else "dataset/multifact_train_nearmiss.jsonl"
mf_te = "dataset/multifact_test_paper233.jsonl" if os.path.exists("dataset/multifact_test_paper233.jsonl") else "dataset/multifact_test.jsonl"
train_v4(arm, init_ckpt=ck, out_dir=out, steps=steps, eval_every=max(1, steps // 2), accum=8, lr=1.0e-4,
         log_path=f"{{out}}/train_log.json", mix_general=0.15, mix_personal=0.10, mix_assistant=0.05,
         mix_multifact=0.50, multifact_train=mf_tr, multifact_test=mf_te,
         mix_mnc=0.20, mnc_train="dataset/mnc_train.jsonl", mnc_test="dataset/mnc_test.jsonl", mnc_n=24,
         check_n=8, chat_n=6, fusion_n=8, first_check=False, curriculum=False,
         lora_rank=16, lora_lr=7e-5, progress_every=25)
""")

STEPS = int(os.environ.get("V2_STEPS", "160"))
BASE_TRAIN_ENV = {{
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TRAIN_DTYPE": "float16",
    "MEM_CKPT": "16",
    "LORA_RANK": "16",
    "LORA_LR": "7e-5",
    "LORA_START": "6",
    "CTX_KALIGN": "0.3",
    "CTX_KD": "0",
    "LAM_JEPA": "0.5",
    "SEM_LAYER": "21",
    "SEM_WRITE": "pool",
    "SEM_RLS": "1",
    "SEM_BX": "x",
    "MEM_ABSTAIN": "carbon",
    "CONF_LR": "2e-2",
    "CONF_BIAS": "0.5",
    "CONF_FEAT": "bounded",
    "CONF_NINV": "0",
    "CTX_NEVER": "0.40",
    "NEVER_W": "0.6",
    "NEVER_HINGE_OFF": "1",
    "PF_LOSS": "1",
    "NT_CHECK": "20",
    "RESTATE": "1",
    "PF_VSLOT": "1",
    "TWIN_NEVER": "1.0",
    "ROUTE_REF": "1",
    "ROUTE_TWIN_ALL": "1",
    "ROUTE_TAIL_ALL": "1",
    "TWIN_N": "1",
    # v2b base architecture (30.52 MiB state):
    "L18_SLOTS_PER_EXP": "1024",
    "SLOT_VAL_DIM": "256",
    "SLOT_VAL_L18_ONLY": "1",
    "MEM_EXTRA_LAYERS": "12",
    "SLOT_CENTER": "1",
    "ROUTER_BAL": "1",
    "ROUTER_BAL_LR": "5e-3",
    "SLOT_LS": "1",
    "SLOT_TOPK": "2",
    "SLOT_TAU": "0.25",
    "SLOT_TEMP": "15",
    "SLOT_MASK_EMPTY": "1",
    "SLOT_CONF": "1",
    "STRENGTH_REFRESH": "1",
    "RLS_ZCA": "1",
    "YMED_READ": "0.5",
    "SLOTK_ORTHO": "1.0",
    "M_HANDOFF_P": "0.60",
    "M_HANDOFF_DAYS": "45.0",
    # v2.1 D1-diagnosis fixes (K=16 length skew + c5 margin + anti-collision + contrastive slot keys):
    "LONG_EP_PROB": "0.75",
    "LONG_EP_MIN": "12",
    "LONG_EP_MAX": "72",
    "TBTT_SESS": "4",
    "QA_MAX_ITEMS": "8",
    "SLOT_CONF_MARGIN": "1",
    "CONF_NO_CUMMAX": "1",
    "PF_PAIR_MARGIN": "0.35",
    "SLOT_WRITE_TOPK": "1",
    "SLOT_POS": "0.2",
    "SLOT_NEG": "0.3",
}}

ENV_V21A = {{**BASE_TRAIN_ENV, "EP_CONSOL_TOPK": "24", "SLOT_LS_LAM": "0.5", "CONF_X_OFF": "0"}}
ENV_V21B = {{**BASE_TRAIN_ENV, "EP_CONSOL_TOPK": "16", "SLOT_LS_LAM": "0.8", "CONF_X_OFF": "1"}}

train_jobs = [
    ("v21a", gpu0, [sys.executable, RUNNER_PY, "v21a", str(STEPS), ck_v2b], ENV_V21A, "/kaggle/working/v21a/run.log"),
    ("v21b", gpu1, [sys.executable, RUNNER_PY, "v21b", str(STEPS), ck_v2b], ENV_V21B, "/kaggle/working/v21b/run.log"),
]
run_pair(train_jobs, "Stage3-Train-v21", poll_sec=300)
shutil.rmtree(TMP_CK, ignore_errors=True)

for arm_t in ("v21a", "v21b"):
    rl = f"/kaggle/working/{{arm_t}}/run.log"
    if os.path.exists(rl):
        for line in open(rl).read().splitlines():
            if line.startswith("CHECK") or line.startswith(\'{{"step"\'):
                print(f"[{{arm_t}}]", line[:260], flush=True)


# ------------------------------------------------------------------ Stage 4: Post-Training Gate Evaluation
def pick_ckpt(arm_name: str):
    blanks = sorted(glob.glob(f"/kaggle/working/{{arm_name}}/*_blank.pt"))
    lasts = sorted(glob.glob(f"/kaggle/working/{{arm_name}}/*_last.pt"))
    return (blanks or lasts)[0] if (blanks or lasts) else None


ck_a = pick_ckpt("v21a")
ck_b = pick_ckpt("v21b")
GATE_DIR = "/kaggle/working/gate_evals"
os.makedirs(GATE_DIR, exist_ok=True)

gate_jobs = []
if ck_a:
    gate_jobs.append(("gate_v21a", gpu0, [sys.executable, "ops/evals/v2_post_gate_eval.py", ck_a, "v21a", GATE_DIR, "v21a_best"],
                      ENV_V21A, f"{{GATE_DIR}}/gate_v21a.log"))
if ck_b:
    gate_jobs.append(("gate_v21b", gpu1, [sys.executable, "ops/evals/v2_post_gate_eval.py", ck_b, "v21b", GATE_DIR, "v21b_best"],
                      ENV_V21B, f"{{GATE_DIR}}/gate_v21b.log"))
if gate_jobs:
    run_pair(gate_jobs, "Stage4-GateEval", poll_sec=180)
assert ck_a and ck_b, f"Missing checkpoint(s): ck_a={{ck_a}}, ck_b={{ck_b}}"

# Keep best (_blank.pt) and remove duplicate _last.pt / _mem.pt to keep /kaggle/working compact (< 5 GB)
for arm_c in ("v21a", "v21b"):
    blanks = glob.glob(f"/kaggle/working/{{arm_c}}/*_blank.pt")
    if blanks:
        for lf in glob.glob(f"/kaggle/working/{{arm_c}}/*_last.pt"):
            os.remove(lf)
    for mf in glob.glob(f"/kaggle/working/{{arm_c}}/*_mem.pt"):
        os.remove(mf)

log("=== FINAL GATE SUMMARY ===")
for gf in sorted(glob.glob(f"{{GATE_DIR}}/gate_*.json")):
    d = json.load(open(gf))
    print(json.dumps({{"tag": d["tag"], "ls_res": d["ls_res"], "wakeup": d["wakeup"],
                      "twin_holdout": d["twin_holdout"], "gate_verdict": d["gate_verdict"]}}, indent=2), flush=True)

subprocess.run("df -h /kaggle/working | tail -1; du -sh /kaggle/working/*", shell=True)
log(f"ALL_DONE total_sec={{round(time.time() - T0)}}")
'''

out_py = os.path.join(os.path.dirname(HERE), "kaggle_v2_slots", "run_v2_slots.py")
with open(out_py, "w") as f:
    f.write(TEMPLATE)
print(f"Built {out_py} ({os.path.getsize(out_py)//1024} KB, overlay xz={len(buf.getvalue())//1024} KB)")
