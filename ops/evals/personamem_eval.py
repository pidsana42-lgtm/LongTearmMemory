"""PersonaMem-v2 (bowen-upenn/PersonaMem-v2, CC-BY-4.0) as an EXTERNAL held-out test — never used for training.
"Snippet mode" (our 0.8B model cannot ingest the 32k/128k histories): per item, reset memory, feed the user turns of the item's
related_conversation_snippet + N_DISTRACT snippets from other personas (shuffled, chunked to <=150 tokens) through the memory,
end_session, then score the 4 MCQ options (correct + 3 incorrect) by mean token log-likelihood given the user_query.
Same items are also scored with memory bypassed (no-memory baseline). Reports accuracy (chance .25) per pref_type and memory lift.
Run from ~/LongTearmMemory with the ckpt's env: python3 ops/evals/personamem_eval.py <ckpt> v9big <n> out.json"""
import csv, json, os, random, sys, time
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from eval_nested import _feed

ckpt, variant, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
N_DISTRACT = int(os.environ.get("PM_DISTRACT", 2))
csv.field_size_limit(10 ** 9)
R = list(csv.DictReader(open("ext_data/personamem_v2/benchmark/text/benchmark.csv")))
rng = random.Random(4242)
by_t = {}
for r in R:
    by_t.setdefault(r["pref_type"], []).append(r)
items = []
per = max(1, n // len(by_t))
for t in sorted(by_t):                       # stratified by pref_type
    items += rng.sample(by_t[t], min(per, len(by_t[t])))

def user_turns(snip):
    try:
        s = json.loads(snip)
    except Exception:
        return []
    return [m["content"] for m in s if isinstance(m, dict) and m.get("role") == "user" and m.get("content")]

dev = "mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
tok = w.tokenizer
mems = [w.memory] + list(getattr(w, "extra_memories", {}).values())

def chunks(text, max_tok=150):
    ids = tok(text, add_special_tokens=False).input_ids
    return [tok.decode(ids[i:i + max_tok]) for i in range(0, len(ids), max_tok)]

@torch.no_grad()
def opt_ll(query, ans, use_mem):
    pre = tok.apply_chat_template([{"role": "user", "content": query}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(pre, add_special_tokens=False).input_ids
    a_ids = tok(ans, add_special_tokens=False).input_ids[:96]
    ids = torch.tensor([p_ids + a_ids], device=dev)
    for m in mems:
        m.online_update = False
    w.bypass_memory = not use_mem
    try:
        lg = w.model(input_ids=ids).logits[0, len(p_ids) - 1:-1].float()
    finally:
        w.bypass_memory = False
        for m in mems:
            m.online_update = True
    return float(F.log_softmax(lg, -1).gather(-1, torch.tensor(a_ids, device=dev)[:, None]).mean())

res, t0 = [], time.time()
for i, r in enumerate(items):
    import ast
    try:
        query = ast.literal_eval(r["user_query"])["content"]
    except Exception:
        query = r["user_query"]
    try:
        wrong = json.loads(r["incorrect_answers"])
    except Exception:
        import ast; wrong = ast.literal_eval(r["incorrect_answers"])
    opts = [r["correct_answer"]] + list(wrong)[:3]
    others = rng.sample([x for x in R if x["persona_id"] != r["persona_id"]], N_DISTRACT)
    snips = [user_turns(r["related_conversation_snippet"])] + [user_turns(x["related_conversation_snippet"]) for x in others]
    rng.shuffle(snips)
    w.memory.reset_memory()
    for m in mems[1:]:
        if hasattr(m, "reset_memory"):
            m.reset_memory()
    with torch.no_grad():
        for turns in snips:
            for t in turns:
                for c in chunks(t):
                    _feed(w, c)
        w.end_session()
    s_mem = [opt_ll(query, o, True) for o in opts]
    s_nom = [opt_ll(query, o, False) for o in opts]
    if os.environ.get("PM_DEBUG"):
        print("[dbg]", r["pref_type"], "mem", [round(x, 3) for x in s_mem], "nomem", [round(x, 3) for x in s_nom], "nsnip", [len(t) for t in snips], flush=True)
    res.append({"type": r["pref_type"], "updated": r["updated"], "mem_ok": int(max(range(4), key=lambda k: s_mem[k]) == 0),
                "nomem_ok": int(max(range(4), key=lambda k: s_nom[k]) == 0),
                "lift_ok": int(max(range(4), key=lambda k: s_mem[k] - s_nom[k]) == 0)})   # did memory raise the correct option most?
    if (i + 1) % 10 == 0:
        print(f"[pm] {i+1}/{len(items)} mem {sum(x['mem_ok'] for x in res)/len(res):.3f} nomem {sum(x['nomem_ok'] for x in res)/len(res):.3f} {time.time()-t0:.0f}s", flush=True)

summ = {"n": len(res), "acc_mem": round(sum(x["mem_ok"] for x in res) / len(res), 3),
        "acc_nomem": round(sum(x["nomem_ok"] for x in res) / len(res), 3),
        "acc_lift": round(sum(x["lift_ok"] for x in res) / len(res), 3)}
for t in sorted(by_t):
    rr = [x for x in res if x["type"] == t]
    if rr:
        summ[f"{t}_mem"] = round(sum(x["mem_ok"] for x in rr) / len(rr), 3)
        summ[f"{t}_nomem"] = round(sum(x["nomem_ok"] for x in rr) / len(rr), 3)
        summ[f"{t}_lift"] = round(sum(x["lift_ok"] for x in rr) / len(rr), 3)
summ.update({"ckpt": ckpt, "distract": N_DISTRACT, "sec": round(time.time() - t0)})
json.dump({"summary": summ, "items": res}, open(out, "w"), indent=1)
print("[personamem]", json.dumps(summ), flush=True)
