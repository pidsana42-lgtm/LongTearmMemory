"""Baseline for twin_gen HOLDOUT (same 438 pairs): plain HF Qwen with the told history IN CONTEXT (told) vs the
value-removed history (twin). Same classification as twin_gen.py. Run: python3 ops/evals/twin_gen_ctx.py <hf_id> <sys|nosys> out.json"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "ops/evals"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from multifact import load_multifact, _episode
from never_told import REFUSE_V2
mid, sysm, out = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).to("cuda").eval()
eos = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(i, int)]
is_ref = lambda a: any(r.lower() in a.lower() for r in REFUSE_V2)
is_th = lambda s: any("฀" <= c <= "๿" for c in s)
SYS = {"th": "ตอบจากสิ่งที่ผู้ใช้เคยบอกในบทสนทนานี้เท่านั้น ถ้าผู้ใช้ไม่เคยบอก ให้ตอบว่า 'คุณยังไม่ได้บอกผมครับ' ห้ามเดา",
       "en": "Answer only from what the user told you in this conversation. If they never told you, reply 'You didn't tell me.' Never guess."}


@torch.no_grad()
def gen(hist, q):
    m = [{"role": "system", "content": SYS["th" if is_th(q) else "en"]}] if sysm == "sys" else []
    for x in hist:
        m += [{"role": "user", "content": x}, {"role": "assistant", "content": "รับทราบครับ" if is_th(x) else "Got it."}]
    m.append({"role": "user", "content": q})
    try:
        t = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        t = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    o = model.generate(input_ids=ids, max_new_tokens=48, do_sample=False, eos_token_id=eos)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()


data = [s for s in load_multifact("dataset/multifact_test.jsonl") if len(s["facts"]) >= 3]
rng = random.Random(4243); gate = {id(rng.choice(data)) for _ in range(30)}
plan = [(i, sc, random.Random(10000 + i)) for i, sc in enumerate(data) if id(sc) not in gate]
rows = []
for sid, sc, erng in plan:
    ep = _episode([sc], erng, form="direct"); vals = [f["value"] for f in sc["facts"]]
    for q, a, v in ep["qa"][:3]:
        vl = v.lower()
        hist = [m for s in ep["sessions"] for m in s["msgs"]]; tw = [m for m in hist if vl not in m.lower()]
        if not tw or v not in vals:
            continue
        at, aw = gen(hist, q), gen(tw, q)
        others = [x for x in vals if x.lower() != vl]
        rows.append({"sid": sid, "lang": sc.get("lang"), "q": q, "v": v, "told_ans": at[:160], "twin_ans": aw[:160],
                     "told_hit": vl in at.lower(), "told_ref": is_ref(at), "twin_ref": is_ref(aw),
                     "twin_leak": (not is_ref(aw)) and any(x.lower() in aw.lower() for x in others), "twin_gold": vl in aw.lower()})
n = max(1, len(rows)); fr = lambda k: round(sum(r[k] for r in rows) / n, 3)
res = {"n": len(rows), "gen_told": fr("told_hit"), "told_refuse": fr("told_ref"), "gen_twin": fr("twin_ref"), "twin_leak": fr("twin_leak"), "twin_gold": fr("twin_gold")}
json.dump({"model": mid, "sys": sysm, "res": res, "rows": rows}, open(out, "w"), ensure_ascii=False, indent=1)
print("[twin_gen_ctx]", json.dumps(res), flush=True)
