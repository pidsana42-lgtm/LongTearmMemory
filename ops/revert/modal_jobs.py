"""Run independent revert scripts on Modal GPUs, one container per job.

  MODAL_PROFILE=thabunsri42 modal run ops/revert/modal_jobs.py --jobs proxy
Each job is (name, command); outputs out/<name>.{md,json,log} come back to
ops/revert/out/.  Keep jobs short: credit is limited.
"""
import os
import subprocess

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", "transformers==5.15.1", "safetensors>=0.4",
                 "huggingface_hub>=0.34", "numpy", "accelerate", "networkx")
    .add_local_dir(HERE, remote_path="/root/revert",
                   ignore=["out/**", "tmp/**", "__pycache__/**", "*.docx", "*.md"])
)
app = modal.App("ltm-revert-jobs", image=image)

GRID = "--alphas 0.5,0.75,1,1.25 --plaus 0,0.1"
SETS = {
    "proxy": [
        ("proxy2_q25_05to15", f"python proxy_logits2.py --large qwen25_15b --small qwen25 {GRID}"),
        ("proxy2_q3_06to17", f"python proxy_logits2.py --large qwen3_17b --small qwen3 {GRID}"),
        ("proxy2_xgen_q25to_q3_17", f"python proxy_logits2.py --large qwen3_17b --small qwen25 {GRID}"),
        ("proxy2_q25_05to3", f"python proxy_logits2.py --large qwen25_3b --small qwen25 {GRID}"),
    ],
    "interp": [
        ("interp_q25", "python proxy_logits2.py --large qwen25_15b --small qwen25 --alphas 1 --gammas 0.2,0.7"),
        ("interp_q3", "python proxy_logits2.py --large qwen3_17b --small qwen3 --alphas 1 --gammas 0.7"),
        ("interp_xgen", "python proxy_logits2.py --large qwen3_17b --small qwen25 --alphas 1 --gammas 0.7"),
    ],
    "gamma_big": [
        ("gamma_q25_05to3", "python proxy_gamma.py --large qwen25_3b --small qwen25"),
        ("gamma_q3_06to4", "python proxy_gamma.py --large qwen3_4b --small qwen3"),
    ],
    "famfree": [
        ("famfree_q25_15", "python family_free.py --large qwen25_15b"),
        ("famfree_q3_17", "python family_free.py --large qwen3_17b"),
        ("famfree_q3_4", "python family_free.py --large qwen3_4b"),
    ],
    "famfree2": [
        ("ff2_q3_17", "python family_free2.py --it Qwen/Qwen3-1.7B --base Qwen/Qwen3-1.7B-Base"),
        ("ff2_q3_4", "python family_free2.py --it Qwen/Qwen3-4B --base Qwen/Qwen3-4B-Base"),
        ("ff2_q25_15", "python family_free2.py --it Qwen/Qwen2.5-1.5B-Instruct --base Qwen/Qwen2.5-1.5B"),
        ("ff2_tinyllama_sheared", "python family_free2.py --it TinyLlama/TinyLlama-1.1B-Chat-v1.0 --base TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T --other princeton-nlp/Sheared-LLaMA-1.3B"),
        ("ff2_tinyllama_l160m", "python family_free2.py --it TinyLlama/TinyLlama-1.1B-Chat-v1.0 --base TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T --other JackFram/llama-160m"),
    ],
    "cpu_heldout_llama": [
        ("heldout_llama32_1b", "python heldout_build.py --tag Llama-3.2-1B --hub-base meta-llama/Llama-3.2-1B --base unsloth/Llama-3.2-1B --it unsloth/Llama-3.2-1B-Instruct"),
    ],
    "cpu_heldout": [
        ("heldout_llama32_1b", "python heldout_build.py --tag Llama-3.2-1B --hub-base meta-llama/Llama-3.2-1B --base unsloth/Llama-3.2-1B --it unsloth/Llama-3.2-1B-Instruct"),
        ("heldout_smollm2_360m", "python heldout_build.py --tag SmolLM2-360M --hub-base HuggingFaceTB/SmolLM2-360M --base HuggingFaceTB/SmolLM2-360M --it HuggingFaceTB/SmolLM2-360M-Instruct"),
        ("heldout_gemma3_1b", "python heldout_build.py --tag gemma-3-1b --hub-base google/gemma-3-1b-pt --base unsloth/gemma-3-1b-pt --it unsloth/gemma-3-1b-it"),
        ("heldout_qwen25_1p5b", "python heldout_build.py --tag Qwen2.5-1.5B --hub-base Qwen/Qwen2.5-1.5B --base Qwen/Qwen2.5-1.5B --it Qwen/Qwen2.5-1.5B-Instruct"),
    ],
    "cpu_mother": [
        ("mother_q25h12", "python mother_compare.py --base Qwen/Qwen2.5-0.5B --models children_heavy12.txt"),
        ("mother_q25h19", "python mother_compare.py --base Qwen/Qwen2.5-0.5B --models children_heavy19.txt"),
        ("mother_q3_06b", "python mother_compare.py --base Qwen/Qwen3-0.6B-Base --models official_qwen3_06b.txt"),
        ("mother_q3_4b", "python mother_compare.py --base Qwen/Qwen3-4B-Base --models official_qwen3_4b.txt"),
        ("mother_moonlight", "python mother_compare.py --base moonshotai/Moonlight-16B-A3B --models official_moonlight.txt"),
    ],
    "cpu_moonlight": [("pick_moonlight", "python official_pick.py --base moonshotai/Moonlight-16B-A3B --post moonshotai/Moonlight-16B-A3B-Instruct --variants official_moonlight.txt")],
    "cpu_pick4b": [("pick_qwen3_4b", "python official_pick.py --base Qwen/Qwen3-4B-Base --post Qwen/Qwen3-4B --variants official_qwen3_4b.txt")],
    "cpu_hfscreen": [("hf_screen_q25", "python hf_screen.py --cands hf_cands_q25_exact.txt --base Qwen/Qwen2.5-0.5B --it Qwen/Qwen2.5-0.5B-Instruct")],
    "sib19": [("sib19", "bash sib19_job.sh")],
    "sibfunc": [("sibfunc_eval", "bash sibfunc_job.sh")],
    "sibapex": [("sibapex_eval", "bash sibapex_job.sh")],
    "sibrows": [("sibrows_heavy12", "python sibling_rows.py --base Qwen/Qwen2.5-0.5B --children children_heavy12.txt --blocks all,4096,256,16,1")],
    "cpu_grams": [("grams_heavy12", "python sibling_plus.py --base Qwen/Qwen2.5-0.5B --children children_heavy12.txt --dump-grams")],
    "sibridge": [("sibridge_heavy12", "python sibling_plus.py --base Qwen/Qwen2.5-0.5B --children children_heavy12.txt")],
    "sibplus": [("sibplus", "bash sibplus_job.sh")],
    "examples": [("examples", "python examples.py")],
    "gamma": [
        ("gamma_q25", "python proxy_gamma.py --large qwen25_15b --small qwen25"),
        ("gamma_q3", "python proxy_gamma.py --large qwen3_17b --small qwen3"),
        ("gamma_xgen", "python proxy_gamma.py --large qwen3_17b --small qwen25"),
    ],
}


@app.function(gpu="L4", timeout=2 * 3600, memory=32768)
def run(name: str, cmd: str) -> dict:
    os.chdir("/root/revert")
    os.makedirs("out", exist_ok=True)
    r = subprocess.run(f"{cmd} --out out/{name} > out/{name}.log 2>&1", shell=True)
    out = {"rc": r.returncode, "name": name}
    for ext in ("md", "json", "log"):
        p = f"out/{name}.{ext}"
        out[ext] = open(p).read() if os.path.exists(p) else ""
    return out


@app.function(cpu=8, memory=32768, timeout=3 * 3600, ephemeral_disk=512 * 1024)
def run_cpu(name: str, cmd: str) -> dict:
    return run.local(name, cmd)


@app.local_entrypoint()
def main(jobs: str = "proxy"):
    dst = os.path.join(HERE, "out")
    fn = run_cpu if jobs.startswith("cpu_") else run
    for res in fn.starmap(SETS[jobs], return_exceptions=True):
        if isinstance(res, Exception):
            print("ERROR", res, flush=True)
            continue
        n = res["name"]
        for ext in ("md", "json", "log"):
            if res[ext]:
                open(os.path.join(dst, f"{n}.{ext}"), "w").write(res[ext])
        print(f"== {n} rc={res['rc']}\n{res['md'] or res['log'][-1500:]}", flush=True)
