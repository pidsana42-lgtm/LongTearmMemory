"""v25 SLOT_CONV unit test: step-0 identical; incremental T=1 decode == full prefill for the conv query; grads flow."""
import os, sys, importlib
sys.path.insert(0, os.getcwd())
import torch
FAIL = []
def check(n, c, i=""):
    print(("PASS " if c else "FAIL ") + n, i); (None if c else FAIL.append(n))
def make(env):
    for k in ["SLOT_ATTN", "SLOT_CONV", "ROUTER_BAL", "SLOT_CONF", "MEM_ABSTAIN", "SLOT_TOPK", "SLOT_TAU", "SLOT_TEMP"]:
        os.environ.pop(k, None)
    os.environ.update(env)
    import Model.nested_memory as NM; importlib.reload(NM)
    torch.manual_seed(0)
    return NM.NestedMemoryLayer(d_model=64, d_mem=32, n_experts=4, n_slots=16, topk=4, n_buffer=8)
A = make({"SLOT_ATTN": "8"}); B = make({"SLOT_ATTN": "8", "SLOT_CONV": "4"})
r = B.load_state_dict(A.state_dict(), strict=False)
check("only sc_w missing", r.missing_keys == ["sc_w"], r.missing_keys)
torch.manual_seed(1); x1 = torch.randn(1, 10, 64); x2 = torch.randn(1, 6, 64)
outs = []
for L in (A, B):
    L.reset_memory()
    with torch.no_grad():
        L(x1); L.consolidate(); outs.append(L(x2))
check("step-0 identical", torch.allclose(outs[0], outs[1], atol=1e-5), float((outs[0] - outs[1]).abs().max()))
with torch.no_grad():
    B.sc_w.normal_(0, 0.3)
    B.__dict__["_sc_cache"] = None
    full = B._slot_conv(x2)                      # prefill all 6 tokens
    B.__dict__["_sc_cache"] = None
    part = [B._slot_conv(x2[:, :3])]             # prefill 3, then decode 3 tokens one by one
    for t in range(3, 6):
        part.append(B._slot_conv(x2[:, t:t + 1]))
    inc = torch.cat(part, 1)
check("decode cache == full prefill", torch.allclose(full, inc, atol=1e-6), float((full - inc).abs().max()))
B.reset_memory(); check("reset clears cache", B.__dict__.get("_sc_cache") is None)
B.keep_grad_state = True
B(x1); B.consolidate(); y = B(x2); y.sum().backward()
check("sc_w gets grad", B.sc_w.grad is not None and float(B.sc_w.grad.abs().sum()) > 0)
print("\nRESULT:", "ALL PASS" if not FAIL else f"FAIL {FAIL}")
