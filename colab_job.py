"""
Colab job: phase-1 training (+ optional LoRA phase 2) then life-simulation eval, all on one VM.
Run on the VM:  python colab_job.py <variant> <epochs> <lora_epochs>
Outputs: /content/ckpt/*.pt, /content/LongTearmMemory/results/eval_<variant>[_lora].json, train_log_<variant>.json
Writes /content/JOB_DONE (or /content/JOB_FAILED) when finished so the local watcher can stop the VM.
"""
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", "/content/hf_cache")


def main() -> None:
    variant = sys.argv[1]
    epochs = int(sys.argv[2])
    lora_epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    max_lives = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    ckpt_dir = "/content/ckpt"
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    from eval_nested import run_eval
    from train_nested import train

    log = train(variant, data_dir="dataset/generated", ckpt_dir=ckpt_dir, epochs=epochs,
                fresh=True, max_lives=max_lives, lora_epochs=lora_epochs)
    (out / f"train_log_{variant}.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    to_eval = [variant] + ([f"{variant}_lora"] if lora_epochs > 0 else [])
    for v in to_eval:
        res = run_eval(v, ckpt_dir=ckpt_dir)
        (out / f"eval_{v}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"=== SUMMARY {v} ===\n" + json.dumps(res["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
        Path("/content/JOB_DONE").write_text("ok")
    except Exception:
        traceback.print_exc()
        Path("/content/JOB_FAILED").write_text(traceback.format_exc())
        raise
