"""LongMemEval (public benchmark; xiaowu0162/longmemeval-cleaned) generation for (a) our in-layer memory and (b) plain HF
Qwen with the history in context. Answers are judged afterwards (lme_judge.py, LLM judge with the gold answer).
mem: only USER turns are written to memory (as in training), sessions in order; the question is asked with empty context.
ctx: full sessions (user+assistant) as chat turns, optionally truncated to the last <budget> tokens.
Run: python3 ops/evals/lme_eval.py mem <ckpt> <oracle|s> <n|all> out.jsonl
     python3 ops/evals/lme_eval.py ctx <hf_id> <oracle|s> <n|all> out.jsonl [budget_tokens]"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "ops/evals"))
import torch
mode, mid, split, n, out = sys.argv[1:6]
budget = int(sys.argv[6]) if len(sys.argv) > 6 else None
R = "/teamspace/studios/this_studio/lme"
data = json.load(open(f"{R}/longmemeval_oracle.json" if split == "oracle" else f"{R}/longmemeval_s_cleaned.json"))
if n != "all":   # stratified by question type, fixed seed
    rng = random.Random(0); by = {}
    for x in data:
        by.setdefault(x["question_type"] + ("_abs" if "_abs" in x["question_id"] else ""), []).append(x)
    k = int(n); per = max(1, k // len(by)); data = [y for v in by.values() for y in rng.sample(v, min(per, len(v)))]
done = set()
if os.path.exists(out):
    done = {json.loads(l)["question_id"] for l in open(out)}
dev = "cuda"
if mode == "mem":
    import train_nested, train_v4 as T
    from config import ProjectConfig
    from Model.qwen_memory import QwenMemoryWrapper
    cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options("v9big"))
    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, mid); w.model.eval()
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).to(dev).eval()
    eos = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(i, int)]

    def render(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
t0 = time.time()
with open(out, "a") as fo, torch.no_grad():
    for i, x in enumerate(data):
        if x["question_id"] in done:
            continue
        q = x["question"]
        if mode == "mem":
            sess = [{"msgs": [t["content"] for t in s if t["role"] == "user"], "gap": 0 if j == 0 else 1}
                    for j, s in enumerate(x["haystack_sessions"])]
            T.live_episode(w, {"sessions": sess, "final_gap": 0})
            ans = w.generate(q, max_new_tokens=64, update_memory=False); L = sum(len(s["msgs"]) for s in sess)
        else:
            turns = [{"role": t["role"], "content": t["content"]} for s in x["haystack_sessions"] for t in s]
            tail = [{"role": "user", "content": q}]
            if budget:
                while turns and len(tok(render(turns + tail), add_special_tokens=False).input_ids) > budget:
                    turns = turns[2:]
            ids = tok(render(turns + tail), return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            o = model.generate(input_ids=ids, max_new_tokens=64, do_sample=False, eos_token_id=eos)
            ans = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip(); L = ids.shape[1]
        fo.write(json.dumps({"question_id": x["question_id"], "question_type": x["question_type"], "question": q,
                             "answer": x["answer"], "hypothesis": ans, "len": L}, ensure_ascii=False) + "\n"); fo.flush()
        if (i + 1) % 20 == 0:
            print(f"[lme] {i+1}/{len(data)} {time.time()-t0:.0f}s", flush=True)
print("[lme] done", time.time() - t0, flush=True)
