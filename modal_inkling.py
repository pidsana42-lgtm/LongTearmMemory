"""Generate the v5d multi-turn fusion TRAIN scenarios with thinkingmachines/Inkling-2-Mini on one Modal GPU (vLLM offline).

Prompts are built locally (same random grid as dataset/gen_fusion_scenarios.py), raw outputs come back and are
parsed / validated locally with the same rules. The held-out TEST split stays with Gemma-4-31B (+ its fallback),
so train and test come from different generator models.

  MODAL_PROFILE=sudthehcxmmar modal run modal_inkling.py --n 900 --smoke 0
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("ltm-inkling-gen")
volume = modal.Volume.from_name("long-term-memory-vol", create_if_missing=True)
image = (modal.Image.from_registry("vllm/vllm-openai:nightly").entrypoint([])
         .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python && python --version'))
MODEL = "thinkingmachines/Inkling-2-Mini"


@app.function(image=image, gpu=["H100", "H200", "B200"], timeout=3 * 3600, volumes={"/vol": volume},
              env={"HF_HOME": "/vol/hf_cache"})
def generate(prompts: list[str], max_tokens: int = 9000, temperature: float = 0.8, effort: str = "low") -> list[str]:
    from vllm import LLM, SamplingParams
    # FP8 KV cache failed to initialise for Inkling on vLLM nightly (2026-11-27) -> bf16 KV (the setting that worked)
    llm = LLM(model=MODEL, tensor_parallel_size=1, max_model_len=16384, gpu_memory_utilization=0.92,
              max_num_seqs=512)
    sp = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens)
    outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], sp,
                    chat_template_kwargs={"reasoning_effort": effort})   # default 0.9 thinks until max_tokens
    volume.commit()
    return [o.outputs[0].text for o in outs]


@app.local_entrypoint()
def main(n: int = 900, smoke: int = 1):
    import random
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset.gen_fusion_scenarios import PROMPT, SITUATIONS, DOMAINS, STYLES, parse_items
    rng = random.Random(4242)
    metas, prompts = [], []
    for i in range((n + 1) // 2 if not smoke else 4):
        lang = "Thai" if rng.random() < 0.65 else "English"
        domain, (sit, desc), style = rng.choice(DOMAINS), rng.choice(list(SITUATIONS.items())), rng.choice(STYLES)
        prompts.append(PROMPT.format(k=2, lang=lang, domain=domain, sit=sit, sit_desc=desc, style=style))
        metas.append(dict(lang=lang[:2].lower(), domain=domain, situation=sit, style=style, gen_model=MODEL))
    print(f"{len(prompts)} prompts -> {MODEL}", flush=True)
    raws = generate.remote(prompts)
    out = Path(__file__).resolve().parent / "dataset" / ("fusion_train.jsonl" if not smoke else "fusion_inkling_smoke.jsonl")
    raw_dump = out.with_suffix(".raw.jsonl")
    ok = bad = 0
    with open(out, "a", encoding="utf-8") as f, open(raw_dump, "w", encoding="utf-8") as fr:
        for m, raw in zip(metas, raws):
            fr.write(json.dumps({"meta": m, "raw": raw}, ensure_ascii=False) + "\n")
            items = parse_items(raw, m)
            ok += len(items)
            bad += int(not items)
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"valid conversations {ok}, unparseable outputs {bad} -> {out}", flush=True)


def _fanout(prompts: list, gpus: int, max_tokens: int, temperature: float, effort: str) -> list:
    """Data-parallel over several GPUs (one vLLM per GPU, each batching its own chunk); order is preserved."""
    k = max(1, min(gpus, len(prompts)))
    chunks = [prompts[i::k] for i in range(k)]
    res = list(generate.starmap([(c, max_tokens, temperature, effort) for c in chunks]))
    out = [None] * len(prompts)
    for i, r in enumerate(res):
        out[i::k] = r
    return out


@app.local_entrypoint()
def v2(n_prompts: int = 1900, effort: str = "low", gpus: int = 3):
    """Bigger, higher-quality train set: v2 grid -> generate -> judge (Inkling, low effort) -> filter/dedupe."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset.fusion_v2 import make_prompts, judge_prompt, parse_judge, finalize
    from dataset.gen_fusion_scenarios import parse_items
    root = Path(__file__).resolve().parent / "dataset"
    prompts, metas = make_prompts(n_prompts)
    print(f"{len(prompts)} generation prompts", flush=True)
    raws = _fanout(prompts, gpus, 10000, 0.8, effort)
    rows = []
    with open(root / "fusion_train_v2.raw.jsonl", "w", encoding="utf-8") as fr:
        for m, raw in zip(metas, raws):
            fr.write(json.dumps({"meta": m, "raw": raw}, ensure_ascii=False) + "\n")
            rows += parse_items(raw, dict(m, gen_model=MODEL))
    print(f"parsed {len(rows)} conversations from {len(raws)} outputs", flush=True)
    _judge_and_finalize(rows, gpus, root)


def _judge_and_finalize(rows: list, gpus: int, root: Path) -> None:
    from dataset.fusion_v2 import judge_prompt, parse_judge, finalize
    verdicts = _fanout([judge_prompt(r) for r in rows], gpus, 3000, 0.0, "low")
    for r, v in zip(rows, verdicts):
        r["judge"] = parse_judge(v)
        r["judge_raw"] = v[-600:]
    with open(root / "fusion_train_v2.all.jsonl", "w", encoding="utf-8") as f:   # save BEFORE filtering
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    test = [json.loads(l) for l in open(root / "fusion_test.jsonl", encoding="utf-8")]
    kept, stats = finalize(rows, test)
    with open(root / "fusion_train_v2.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("STATS", json.dumps(stats), flush=True)


@app.function(image=image, gpu=["H100"], timeout=3600, volumes={"/vol": volume}, env={"HF_HOME": "/vol/hf_cache"})
def bench(prompts: list[str], spec: str = "none", max_tokens: int = 4000, temperature: float = 0.8) -> dict:
    """Throughput of one H100 with/without speculative decoding (dspark = Inkling's bundled drafter, ngram, mtp)."""
    import time
    from vllm import LLM, SamplingParams
    cfg = {"dspark": {"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"},
           "mtp": {"method": "mtp", "num_speculative_tokens": 3},
           "ngram": {"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4, "prompt_lookup_min": 2}}
    kw = {"speculative_config": cfg[spec]} if spec != "none" else {}
    try:
        llm = LLM(model=MODEL, tensor_parallel_size=1, max_model_len=16384, gpu_memory_utilization=0.92,
                  max_num_seqs=512, **kw)
    except Exception as e:
        return {"spec": spec, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    sp = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens)
    msgs = [[{"role": "user", "content": p}] for p in prompts]
    t = time.time()
    outs = llm.chat(msgs, sp, chat_template_kwargs={"reasoning_effort": "low"})
    dt = time.time() - t
    toks = sum(len(o.outputs[0].token_ids) for o in outs)
    return {"spec": spec, "temperature": temperature, "n": len(prompts), "sec": round(dt, 1), "out_tokens": toks,
            "tok_per_s": round(toks / dt, 1)}


@app.local_entrypoint()
def spec_bench(n: int = 128):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset.fusion_v2 import make_prompts
    prompts, _ = make_prompts(n, seed=31)
    runs = [(s, t) for s in ("none", "dspark", "mtp", "ngram") for t in (0.8, 0.0)]
    for r in bench.starmap([(prompts, s, 4000, t) for s, t in runs]):
        print("BENCH", json.dumps(r), flush=True)


@app.local_entrypoint()
def judge_only(gpus: int = 3):
    """Re-run judge + filter on the saved raw v2 generations (no regeneration)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset.gen_fusion_scenarios import parse_items
    root = Path(__file__).resolve().parent / "dataset"
    rows = []
    for l in open(root / "fusion_train_v2.raw.jsonl", encoding="utf-8"):
        d = json.loads(l)
        rows += parse_items(d["raw"], dict(d["meta"], gen_model=MODEL))
    print(f"parsed {len(rows)} conversations", flush=True)
    _judge_and_finalize(rows, gpus, root)


@app.cls(image=image, gpu=["H100"], timeout=3 * 3600, volumes={"/vol": volume}, env={"HF_HOME": "/vol/hf_cache"},
         scaledown_window=240)
class Ink:
    """Warm vLLM server: generation and judging of a round reuse the same loaded model (no second load)."""

    @modal.enter()
    def load(self):
        from vllm import LLM
        # 32k context: high reasoning effort can think for >10k tokens before writing the JSON
        self.llm = LLM(model=MODEL, tensor_parallel_size=1, max_model_len=32768, gpu_memory_utilization=0.92,
                       max_num_seqs=512)

    @modal.method()
    def run(self, prompts: list, max_tokens: int, temperature: float, effort: str) -> list:
        from vllm import SamplingParams
        sp = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens)
        outs = self.llm.chat([[{"role": "user", "content": p}] for p in prompts], sp,
                             chat_template_kwargs={"reasoning_effort": effort})
        return [o.outputs[0].text for o in outs]


def _fanout_warm(ink, prompts, gpus, max_tokens, temperature, effort):
    k = max(1, min(gpus, len(prompts)))
    chunks = [prompts[i::k] for i in range(k)]
    res = list(ink.run.starmap([(c, max_tokens, temperature, effort) for c in chunks]))
    out = [None] * len(prompts)
    for i, r in enumerate(res):
        out[i::k] = r
    return out


@app.local_entrypoint()
def forever(rounds: int = 20, n_prompts: int = 1000, gpus: int = 3, start: int = 3, judge_round1: bool = False,
            gen_effort: str = "low", judge_effort: str = "low", gen_max_tokens: int = 10000, judge_max_tokens: int = 3000):
    """Keep adding judged multi-turn data round after round; every round is saved locally AND pushed to HF at once,
    so nothing is lost when credits run out (the loop stops on the first failure)."""
    import sys, time
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from huggingface_hub import HfApi
    from dataset.fusion_v2 import make_prompts, judge_prompt, parse_judge, finalize, signature, normalize, usable
    from dataset.gen_fusion_scenarios import parse_items
    root = Path(__file__).resolve().parent / "dataset"
    outdir = root / "fusion_rounds"
    outdir.mkdir(exist_ok=True)
    test = [json.loads(l) for l in open(root / "fusion_test.jsonl", encoding="utf-8")]
    seen = set()
    for f in [root / "fusion_train.jsonl", root / "fusion_train_v2.jsonl", *sorted(outdir.glob("round_*_kept.jsonl"))]:
        if f.exists():
            seen |= {signature(json.loads(l)) for l in open(f, encoding="utf-8")}
    print(f"dedupe base: {len(seen)} conversations", flush=True)
    api, ink = HfApi(), Ink()
    total = 0

    def push(f, msg):
        try:
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f"fusion_multiturn/rounds/{f.name}",
                            repo_id="Jommarn/Thai-LifeSim-PersonalMemory", repo_type="dataset", commit_message=msg)
            return "pushed to HF"
        except Exception as e:
            return f"HF push failed ({type(e).__name__}) - kept locally"

    if judge_round1:   # the first 864 Inkling conversations were never judged: judge + normalize them now
        try:
            r1 = [normalize(json.loads(l)) for l in open(root / "fusion_train.jsonl", encoding="utf-8")]
            r1 = [r for r in r1 if usable(r)]
            vs = _fanout_warm(ink, [judge_prompt(r) for r in r1], gpus, 3000, 0.0, "low")
            for r, v in zip(r1, vs):
                r["judge"] = parse_judge(v)
            k1, st1 = finalize(r1, test, set())
            f1 = outdir / "round_1_judged_kept.jsonl"
            f1.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in k1), encoding="utf-8")
            print(f"ROUND 1 re-judged {json.dumps(st1)} | {push(f1, f'round 1 judged: {len(k1)} kept')}", flush=True)
        except Exception as e:
            print(f"ROUND 1 judge STOPPED: {type(e).__name__}: {str(e)[:300]}", flush=True)
            return
    for rnd in range(start, start + rounds):
        t0 = time.time()
        try:
            prompts, metas = make_prompts(n_prompts, seed=1000 + rnd)
            raws = _fanout_warm(ink, prompts, gpus, gen_max_tokens, 0.8, gen_effort)
            rows = []
            for m, raw in zip(metas, raws):
                rows += parse_items(raw, dict(m, gen_model=MODEL, round=rnd, gen_effort=gen_effort, judge_effort=judge_effort))
            rows = [r for r in map(normalize, rows) if usable(r)]
            verdicts = _fanout_warm(ink, [judge_prompt(r) for r in rows], gpus, judge_max_tokens, 0.0, judge_effort)
            for r, v in zip(rows, verdicts):
                r["judge"] = parse_judge(v)
            kept, stats = finalize(rows, test, seen)
        except Exception as e:
            print(f"ROUND {rnd} STOPPED: {type(e).__name__}: {str(e)[:300]}", flush=True)
            break
        fa, fk = outdir / f"round_{rnd}_all.jsonl", outdir / f"round_{rnd}_kept.jsonl"
        fa.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        fk.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        total += len(kept)
        pushed = push(fk, f"fusion round {rnd}: +{len(kept)} judged conversations")
        push(fa, f"fusion round {rnd}: all generations with judge scores")
        print(f"ROUND {rnd} {json.dumps(stats)} | parsed {len(rows)}/{2 * len(prompts)} | total new {total} | "
              f"{time.time() - t0:.0f}s | {pushed}", flush=True)
