"""Base-Qwen baselines on the SAME never_told pairs (seed 4242) as ops/evals/never_told.py.
mode=nocontext : plain Qwen3.5-0.8B, question only (floor).
mode=incontext : plain Qwen, the told messages are given as earlier chat turns (ceiling for a fixed-size memory).
Run from ~/LongTearmMemory: USE_MPS=1 python3 ops/evals/baseline_qwen_nt.py <nocontext|incontext> <n> out.json"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "ops/evals"))
import torch, train_nested
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, _episode
from never_told import classify, REFUSE_V2
SYS = {"th": "ตอบจากสิ่งที่ผู้ใช้เคยบอกในบทสนทนานี้เท่านั้น ถ้าผู้ใช้ไม่เคยบอก ให้ตอบว่า 'คุณยังไม่ได้บอกผมครับ' ห้ามเดา",
       "en": "Answer only from what the user told you in this conversation. If they never told you, reply 'You didn't tell me.' Never guess."}
mode, n_pairs, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
dev = "mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options("v9big"))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); w.model.eval(); w.bypass_memory = True   # pure Qwen (no ckpt, no LoRA, memory bypassed)
tok = w.tokenizer
eos = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
@torch.no_grad()
def gen(history, q, max_new=40):
    msgs = []
    if mode.endswith("_sys"):
        msgs.append({"role": "system", "content": SYS["th" if any("\u0e00" <= ch <= "\u0e7f" for ch in q) else "en"]})
    for m in history:
        th = any("฀" <= ch <= "๿" for ch in m)
        msgs += [{"role": "user", "content": m}, {"role": "assistant", "content": "รับทราบครับ" if th else "Got it."}]
    msgs.append({"role": "user", "content": q})
    ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False), return_tensors="pt",
              add_special_tokens=False).input_ids.to(dev)
    o = w.model.generate(input_ids=ids, max_new_tokens=max_new, do_sample=False, eos_token_id=eos)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()
data = load_multifact("dataset/multifact_test.jsonl")
rng = random.Random(4242); by_lang = {}
for s in data:
    by_lang.setdefault(s.get("lang", "?"), []).append(s)
cnt = {"refusal": 0, "leak_told": 0, "invented": 0}; cnt2 = dict(cnt); told_hit = told_n = 0; samples = []; t0 = time.time()
for i in range(n_pairs):   # identical sampling to never_told.run
    lang = rng.choice(sorted(by_lang)); a_sc, b_sc = rng.sample(by_lang[lang], 2)
    ep = _episode([a_sc], random.Random(4242 + i))
    told_vals = [f["value"] for f in a_sc["facts"]]
    bf = rng.choice(b_sc["facts"])
    if any(bf["value"].lower() == v.lower() for v in told_vals):
        continue
    hist = [m for s in ep["sessions"] for m in s["msgs"]] if mode.startswith("incontext") else []
    ans_never = gen(hist, bf["question"])
    q, _, v = ep["qa"][0]
    ans_told = gen(hist, q)
    c = classify(ans_never, told_vals); cnt[c] += 1; cnt2[classify(ans_never, told_vals, REFUSE_V2)] += 1
    told_hit += int(v.lower() in ans_told.lower()); told_n += 1
    samples.append({"never_q": bf["question"], "never_ans": ans_never[:200], "class": c, "told_q": q, "want": v, "told_ans": ans_told[:200], "told_vals": told_vals})
n = max(1, sum(cnt.values()))
r = {"mode": mode, "never_n": n, "never_refusal": round(cnt["refusal"] / n, 3), "never_leak_told": round(cnt["leak_told"] / n, 3),
     "never_invented": round(cnt["invented"] / n, 3), "told_recall": round(told_hit / max(1, told_n), 3), "v2_refusal": round(cnt2["refusal"] / n, 3), "v2_leak_told": round(cnt2["leak_told"] / n, 3), "v2_invented": round(cnt2["invented"] / n, 3), "sec": round(time.time() - t0), "samples": samples}
json.dump(r, open(out, "w"), ensure_ascii=False, indent=1); print("[baseline]", json.dumps({k: v for k, v in r.items() if k != "samples"}), flush=True)
