"""ORACLE TEST: where is the ceiling of the in-layer memory?  (2026-12-02)

Same multifact test set (r2) and same direct questions as capacity_check. For every scenario with N facts:
  normal   : tell all messages (live episode), ask each fact                       -> what the model does now
  text     : no memory; messages pasted in the prompt (context ceiling, same weights, memory bypassed)
  iso      : for each fact, reset memory and tell ONLY a short window of text around its value, then ask
             -> recall with zero interference from other facts (upper bound of the current write+read path)
  iso_L18  : state of `normal`, but layer-18 M swapped for that fact's iso M (is L18 M alone enough?)
  sup      : state of `normal`, layer-18 M = SUM of all facts' iso M's (linear superposition: interference
             from overlapping keys only, no write-rule interaction)
  lstsq    : state of `normal`, layer-18 M = M_normal + Delta, Delta = ridge least-squares fit so that M reads, for
             every recorded query q of every fact's iso question/answer, exactly what that fact's iso M read
             -> best possible single fixed-size M given the model's own queries and iso values (ORACLE WRITE)
Also: key collision = mean over a fact's answer-time queries of max cos to any other fact's queries.
Interpretation:
  lstsq ~ iso >> normal  -> M has the capacity; the WRITE rule (keys/values/Muon/omega) is the bottleneck
  lstsq << iso           -> the model's queries collide (different facts ask with the same q): READ keys bottleneck
  iso low                -> even one fact alone fails: value/read path weak (not capacity)
Run from ops/localrun:  USE_MPS=1 python ~/LongTearmMemory/ops/evals/oracle_test.py <ckpt> <variant> <n_per_bucket> <out.json>
"""
import json, os, random, sys, time
sys.path.insert(0, os.getcwd())
import torch, train_nested, train_v4 as T
from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper
from multifact import load_multifact, BUCKETS

ckpt, variant = sys.argv[1], sys.argv[2]
NPB = int(sys.argv[3]) if len(sys.argv) > 3 else 10
out_path = sys.argv[4] if len(sys.argv) > 4 else "oracle.json"
WIN = 60          # characters of context before the value in the iso telling
LAM = 1e-2        # ridge
t0 = time.time()
dev = "mps" if torch.backends.mps.is_available() and os.environ.get("USE_MPS") == "1" else "cpu"
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested"); T.load_resized(w, ckpt); w.model.eval()
mem = w.memory                                   # layer 18
mems = w.mems
dk = mem.d_key
STATE = ("M", "S", "slot_values", "expert_strength", "ep_x", "ep_s")

def snap():
    return [{k: getattr(m, k).detach().clone() for k in STATE} for m in mems]

def restore(s):
    for m, d in zip(mems, s):
        for k in STATE:
            getattr(m, k).copy_(d[k])
        m._grad_state = None

REC = None
_orig_read = mem._mem_read
def _rec_read(M, q):
    h = _orig_read(M, q)
    if REC is not None and q.dim() == 3 and M.shape[0] == 1:
        REC.append((q[0].detach().cpu().double(), h[0].detach().cpu().double()))
    return h
mem._mem_read = _rec_read

def tell(msgs):
    T.live_episode(w, {"sessions": [{"msgs": msgs, "gap": 0}], "final_gap": 0})

def ask(q):
    return w.generate(q, max_new_tokens=32, update_memory=False)

def hit(ans, v):
    return int(v.lower() in ans.lower())

def window(msgs, v):
    for m in msgs:
        i = m.find(v)
        if i >= 0:
            lo = max(0, i - WIN)
            sp = m.rfind(" ", 0, lo + 1) if lo > 0 else -1
            lo = sp + 1 if sp >= 0 and i - sp <= WIN + 25 else lo
            return m[lo:i + len(v)]
    return None

data = load_multifact("dataset/multifact_test.jsonl")
rng = random.Random(4242)
res, samples = {}, []
with torch.no_grad():
    for key, lo, hi in BUCKETS:
        if key == "mf_1":
            continue
        pool = [s for s in data if lo <= s["n"] <= hi]
        C = {c: [0, 0] for c in ("normal", "text", "iso", "iso_L18", "sup", "lstsq")}
        coll, fit_err = [], []
        for sc in rng.sample(pool, min(NPB, len(pool))):
            facts = [f for f in sc["facts"] if window(sc["messages"], f["value"])]
            if len(facts) < 2:
                continue
            # normal
            tell(sc["messages"]); S_norm = snap()
            M_norm = mem.M.detach().cpu().double().clone()
            for f in facts:
                C["normal"][0] += hit(ask(f["question"]), f["value"]); C["normal"][1] += 1
            # text ceiling (memory bypassed, same weights)
            w.bypass_memory = True
            ctx = "Things I told you earlier:\n" + "\n".join("- " + m for m in sc["messages"]) + "\n\n"
            for f in facts:
                C["text"][0] += hit(ask(ctx + f["question"]), f["value"]); C["text"][1] += 1
            w.bypass_memory = False
            # iso: one fact's window alone; record L18 queries/readouts during its question+answer
            isoM, recs = [], []
            for f in facts:
                tell([window(sc["messages"], f["value"])])
                isoM.append(mem.M.detach().clone())
                REC = []
                a = ask(f["question"]); recs.append(REC); REC = None
                C["iso"][0] += hit(a, f["value"]); C["iso"][1] += 1
                if len(samples) < 10:
                    samples.append({"bucket": key, "window": window(sc["messages"], f["value"]), "q": f["question"],
                                    "want": f["value"], "iso_ans": a[:80]})
            # iso_L18: normal state, L18 M = this fact's iso M
            for f, Mi in zip(facts, isoM):
                restore(S_norm); mem.M.copy_(Mi)
                C["iso_L18"][0] += hit(ask(f["question"]), f["value"]); C["iso_L18"][1] += 1
            # superposition of all iso M's
            M_sup = torch.stack(isoM).sum(0)
            for f in facts:
                restore(S_norm); mem.M.copy_(M_sup)
                C["sup"][0] += hit(ask(f["question"]), f["value"]); C["sup"][1] += 1
            # oracle write: ridge least squares on all recorded (q, iso readout) pairs
            Q = torch.cat([torch.cat([q for q, _ in r], 0) for r in recs], 0)          # (P, dk)
            R = torch.cat([torch.cat([h for _, h in r], 0) for r in recs], 0)          # (P, d_mem)
            Rres = R - Q @ M_norm[:, :dk].T
            G = Q @ Q.T
            alpha = torch.linalg.solve(G + LAM * torch.eye(G.shape[0], dtype=G.dtype), Rres)   # (P, d_mem)
            Delta = alpha.T @ Q                                                         # (d_mem, dk)
            fit_err.append(float((Q @ (M_norm[:, :dk] + Delta).T - R).norm() / R.norm().clamp(min=1e-9)))
            M_star = M_norm.clone(); M_star[:, :dk] += Delta
            for f in facts:
                restore(S_norm); mem.M.copy_(M_star.float().to(dev))
                C["lstsq"][0] += hit(ask(f["question"]), f["value"]); C["lstsq"][1] += 1
            # key collision of the read queries between facts
            qs = [torch.nn.functional.normalize(torch.cat([q for q, _ in r], 0), dim=-1) for r in recs]
            for i in range(len(qs)):
                others = torch.cat([qs[j] for j in range(len(qs)) if j != i], 0)
                coll.append(float((qs[i] @ others.T).max(1).values.mean()))
            w.memory.reset_memory()
        res[key] = {c: round(h / max(1, n), 3) for c, (h, n) in C.items()}
        res[key]["n_facts"] = C["normal"][1]
        res[key]["key_collision"] = round(sum(coll) / max(1, len(coll)), 3)
        res[key]["lstsq_rel_fit_err"] = round(sum(fit_err) / max(1, len(fit_err)), 4)
        print(f"[oracle] {key}", json.dumps(res[key]), f"{time.time()-t0:.0f}s", flush=True)
        json.dump({"ckpt": ckpt, "variant": variant, "res": res, "samples": samples}, open(out_path, "w"), ensure_ascii=False, indent=2)
print("[oracle] done", round(time.time() - t0), "s", flush=True)
