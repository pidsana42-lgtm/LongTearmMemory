"""Length/capacity sweep, plain HF Qwen with the conversation IN CONTEXT (see length_sweep_common).
budget = 'full' or a max number of history tokens (oldest turns dropped first = sliding window). Reports the KV-cache
size of the context actually used, to compare with the fixed 43 MiB memory.
Run: python3 ops/evals/length_sweep_ctx.py <hf_id> <full|tokens> <sys|nosys> out.json [Ks comma]"""
import json, os, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "ops/evals"))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from never_told import REFUSE_V2
from length_sweep_common import build, KS

mid, budget, sysm, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
ks = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else KS
dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else (torch.float16 if dev == "cuda" else torch.float32)
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype).to(dev).eval()
c = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
lt = getattr(c, "layer_types", None) or ["full_attention"] * c.num_hidden_layers
n_full = sum(t == "full_attention" for t in lt)
hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
kv_bytes_tok = 2 * n_full * c.num_key_value_heads * hd * 2
print(f"[ctx] full-attn layers {n_full}/{len(lt)} kv bytes/token {kv_bytes_tok}", flush=True)
eos = [i for i in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(i, int)]
is_th = lambda s: any("฀" <= ch <= "๿" for ch in s)
is_ref = lambda a: any(r.lower() in a.lower() for r in REFUSE_V2)
SYS = {"th": "ตอบจากสิ่งที่ผู้ใช้เคยบอกในบทสนทนานี้เท่านั้น ถ้าผู้ใช้ไม่เคยบอก ให้ตอบว่า 'คุณยังไม่ได้บอกผมครับ' ห้ามเดา",
       "en": "Answer only from what the user told you in this conversation. If they never told you, reply 'You didn't tell me.' Never guess."}


def render(msgs):
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def gen(history, q):
    head = [{"role": "system", "content": SYS["th" if is_th(q) else "en"]}] if sysm == "sys" else []
    turns = []
    for m in history:
        turns += [{"role": "user", "content": m}, {"role": "assistant", "content": "รับทราบครับ" if is_th(m) else "Got it."}]
    tail = [{"role": "user", "content": q}]
    if budget != "full":
        B = int(budget); base = len(tok(render(head + tail), add_special_tokens=False).input_ids)
        while turns and len(tok(render(head + turns + tail), add_special_tokens=False).input_ids) - base > B:
            turns = turns[2:]
    ids = tok(render(head + turns + tail), return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    o = model.generate(input_ids=ids, max_new_tokens=40, do_sample=False, eos_token_id=eos)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip(), ids.shape[1]


rows, t0 = [], time.time()
for E in build(ks):
    hist = [m for s in E["ep"]["sessions"] for m in s["msgs"]]
    for q, a, v, pos in E["told"]:
        ans, L = gen(hist, q)
        rows.append({"K": E["K"], "e": E["e"], "lang": E["lang"], "n_facts": E["n_facts"], "kind": "told", "pos": pos, "ctx_tok": L,
                     "hit": v.lower() in ans.lower(), "ref": is_ref(ans), "ans": ans[:120], "v": v})
    for q, v in E["never"]:
        ans, L = gen(hist, q)
        rows.append({"K": E["K"], "e": E["e"], "lang": E["lang"], "n_facts": E["n_facts"], "kind": "never", "ctx_tok": L,
                     "ref": is_ref(ans), "ans": ans[:120]})
    print(f"[ctx] K={E['K']} e={E['e']} facts={E['n_facts']} {time.time()-t0:.0f}s", flush=True)
res = {"kv_bytes_per_token": kv_bytes_tok}
for K in sorted({r["K"] for r in rows}):
    t = [r for r in rows if r["K"] == K and r["kind"] == "told"]; n_ = [r for r in rows if r["K"] == K and r["kind"] == "never"]
    old = [r for r in t if r["pos"] == 0]; ct = sum(r["ctx_tok"] for r in t) / max(1, len(t))
    res[K] = {"n_told": len(t), "recall": round(sum(r["hit"] for r in t) / max(1, len(t)), 3),
              "told_refuse": round(sum(r["ref"] for r in t) / max(1, len(t)), 3),
              "never_refuse": round(sum(r["ref"] for r in n_) / max(1, len(n_)), 3),
              "recall_oldest": round(sum(r["hit"] for r in old) / max(1, len(old)), 3) if old else None,
              "mean_ctx_tokens": round(ct), "kv_MiB": round(ct * kv_bytes_tok / 2**20, 2)}
json.dump({"model": mid, "budget": budget, "sys": sysm, "res": res, "rows": rows}, open(out, "w"), ensure_ascii=False, indent=1)
print("[ctx]", json.dumps(res), flush=True)
