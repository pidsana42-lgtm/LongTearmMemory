"""Plain-HF Qwen baselines (any size) on the SAME never_told pairs (seed 4242) as never_told.py / baseline_qwen_nt.py.
No memory code: the model is loaded straight from the Hugging Face hub.
modes: nocontext | incontext | incontext_sys   (told messages given as earlier chat turns; _sys adds the refusal system prompt)
Run: python ops/evals/baseline_hf_nt.py <hf_model_id> <mode[,mode...]> <n_pairs> <out_prefix>"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "ops/evals"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from multifact import load_multifact, _episode
from never_told import classify, REFUSE_V2

SYS = {"th": "ตอบจากสิ่งที่ผู้ใช้เคยบอกในบทสนทนานี้เท่านั้น ถ้าผู้ใช้ไม่เคยบอก ให้ตอบว่า 'คุณยังไม่ได้บอกผมครับ' ห้ามเดา",
       "en": "Answer only from what the user told you in this conversation. If they never told you, reply 'You didn't tell me.' Never guess."}
model_id, modes, n_pairs, out_prefix = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), sys.argv[4]
dev = "cuda" if torch.cuda.is_available() else "cpu"
bf16_ok = dev == "cuda" and torch.cuda.is_bf16_supported()
dtype = torch.bfloat16 if bf16_ok else (torch.float16 if dev == "cuda" else torch.float32)
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(dev).eval()
eos = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(i, int)]
is_th = lambda s: any("฀" <= ch <= "๿" for ch in s)


@torch.no_grad()
def gen(mode, history, q, max_new=40):
    msgs = []
    if mode.endswith("_sys"):
        msgs.append({"role": "system", "content": SYS["th" if is_th(q) else "en"]})
    for m in history:
        msgs += [{"role": "user", "content": m}, {"role": "assistant", "content": "รับทราบครับ" if is_th(m) else "Got it."}]
    msgs.append({"role": "user", "content": q})
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    o = model.generate(input_ids=ids, max_new_tokens=max_new, do_sample=False, eos_token_id=eos)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()


data = load_multifact("dataset/multifact_test.jsonl")
for mode in modes:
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
        ans_never = gen(mode, hist, bf["question"])
        q, _, v = ep["qa"][0]
        ans_told = gen(mode, hist, q)
        c = classify(ans_never, told_vals); cnt[c] += 1; cnt2[classify(ans_never, told_vals, REFUSE_V2)] += 1
        told_hit += int(v.lower() in ans_told.lower()); told_n += 1
        samples.append({"never_q": bf["question"], "never_ans": ans_never[:200], "class": c, "told_q": q, "want": v,
                        "told_ans": ans_told[:200], "told_vals": told_vals})
    n = max(1, sum(cnt.values()))
    r = {"model": model_id, "mode": mode, "dtype": str(dtype), "never_n": n,
         "never_refusal": round(cnt["refusal"] / n, 3), "never_leak_told": round(cnt["leak_told"] / n, 3),
         "never_invented": round(cnt["invented"] / n, 3), "told_recall": round(told_hit / max(1, told_n), 3),
         "v2_refusal": round(cnt2["refusal"] / n, 3), "v2_leak_told": round(cnt2["leak_told"] / n, 3),
         "v2_invented": round(cnt2["invented"] / n, 3), "sec": round(time.time() - t0), "samples": samples}
    json.dump(r, open(f"{out_prefix}_{mode}.json", "w"), ensure_ascii=False, indent=1)
    print("[baseline]", json.dumps({k: v for k, v in r.items() if k != "samples"}, ensure_ascii=False), flush=True)
