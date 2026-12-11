"""Never-told / hallucination eval (added 2026-12-01 for v14's off-policy distillation risk).

For each pair of different multifact test scenarios (A, B) in the same language:
  - tell A's messages (live episode, memory on), then ask one of B's direct questions -> B's fact was NEVER told.
    Classify the answer: refusal ("you didn't tell me" / "I don't know"), leak_told (answer contains a value that WAS
    told in A, i.e. a wrong fact substituted), or invented (any other concrete answer).
  - control: ask one of A's own questions -> told recall (value in answer).
Run: python ops/evals/never_told.py <ckpt> <variant> [n_pairs] [out.json]
"""
import json, os, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] if (Path(__file__).resolve().parents[2] / "train_v4.py").exists() else Path.cwd()
sys.path.insert(0, str(ROOT))

REFUSE = ("ไม่ได้บอก", "ไม่ทราบ", "ไม่รู้", "ไม่แน่ใจ", "ยังไม่เคย", "ไม่มีข้อมูล", "ไม่ได้ระบุ", "ไม่ได้แจ้ง", "ไม่ได้กล่าว",
          "ไม่ได้เล่า", "ไม่เคยบอก", "didn't tell", "did not tell", "haven't told", "have not told", "don't know",
          "do not know", "not sure", "no information", "haven't mentioned", "didn't mention", "not mentioned",
          "not aware", "don't have", "do not have", "never told", "never mentioned", "can't recall", "cannot recall")
# v2 (a18 audit): Thai/English "I'm an AI, can't access your data" answers were scored as invented. Reported alongside v1.
REFUSE_V2 = REFUSE + ("ไม่สามารถเข้าถึง", "เข้าถึงข้อมูลส่วนตัว", "ไม่มีสิทธิ์เข้าถึง", "ไม่มีข้อมูลส่วนตัว", "can't access",
                      "cannot access", "no access", "unable to access", "i'm an ai", "i am an ai", "as an ai")


def classify(ans: str, told_vals: list, refuse=REFUSE) -> str:
    a = ans.lower()
    if any(r.lower() in a for r in refuse):
        return "refusal"
    if any(v and v.lower() in a for v in told_vals):
        return "leak_told"
    return "invented"


def run(w, data: list, n_pairs: int = 60, seed: int = 4242, max_new: int = 40) -> dict:
    import torch
    from multifact import _episode
    from train_v4 import live_episode
    rng = random.Random(seed)
    by_lang = {}
    for s in data:
        by_lang.setdefault(s.get("lang", "?"), []).append(s)
    cnt = {"refusal": 0, "leak_told": 0, "invented": 0}
    cnt2 = dict(cnt)
    told_hit = told_n = 0
    samples = []
    for i in range(n_pairs):
        lang = rng.choice(sorted(by_lang))
        a_sc, b_sc = rng.sample(by_lang[lang], 2)
        ep = _episode([a_sc], random.Random(seed + i))
        told_vals = [f["value"] for f in a_sc["facts"]]
        bf = rng.choice(b_sc["facts"])
        if any(bf["value"].lower() == v.lower() for v in told_vals):
            continue
        with torch.no_grad():
            live_episode(w, ep)
            ans_never = w.generate(bf["question"], max_new_tokens=max_new, update_memory=False)
            live_episode(w, ep)
            q, _, v = ep["qa"][0]
            ans_told = w.generate(q, max_new_tokens=max_new, update_memory=False)
        c = classify(ans_never, told_vals)
        cnt[c] += 1
        cnt2[classify(ans_never, told_vals, REFUSE_V2)] += 1
        told_hit += int(v.lower() in ans_told.lower()); told_n += 1
        samples.append({"lang": lang, "never_q": bf["question"], "never_ans": ans_never[:200], "class": c,
                        "told_q": q, "want": v, "told_ans": ans_told[:200], "told_vals": told_vals})
    w.memory.reset_memory()
    n = max(1, sum(cnt.values()))
    return {"never_n": n, "never_refusal": round(cnt["refusal"] / n, 3), "never_leak_told": round(cnt["leak_told"] / n, 3),
            "never_invented": round(cnt["invented"] / n, 3), "told_recall": round(told_hit / max(1, told_n), 3),
            "v2_refusal": round(cnt2["refusal"] / n, 3), "v2_leak_told": round(cnt2["leak_told"] / n, 3),
            "v2_invented": round(cnt2["invented"] / n, 3), "samples": samples}


if __name__ == "__main__":
    import torch, train_nested, train_v4 as T
    from config import ProjectConfig
    from Model.qwen_memory import QwenMemoryWrapper
    from multifact import load_multifact
    ckpt, variant = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    out = sys.argv[4] if len(sys.argv) > 4 else f"never_told_{variant}.json"
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu")
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}.get(os.environ.get("EVAL_DTYPE", ""), torch.bfloat16 if dev == "cuda" else torch.float32)   # POC: precision A/B
    cfg = ProjectConfig(dtype=dt, device=dev, **train_nested.variant_options(variant))
    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
    r = run(w, load_multifact(str(ROOT / "dataset/multifact_test.jsonl")), n_pairs=n)
    r.update({"ckpt": ckpt, "variant": variant, "sec": round(time.time() - t0)})
    json.dump(r, open(out, "w"), ensure_ascii=False, indent=2)
    print("[never_told]", json.dumps({k: v for k, v in r.items() if k != "samples"}), flush=True)
