"""v24 SLOT_ATTN unit test: step-0 equivalence with the old read, grads flow, consolidation uses the same address."""
import os, sys, importlib
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F
FAIL = []
def check(n, c, i=""):
    print(("PASS " if c else "FAIL ") + n, i); (None if c else FAIL.append(n))
def make(env):
    for k in ["SLOT_ATTN", "ROUTER_BAL", "SLOT_CONF", "MEM_ABSTAIN", "SLOT_TOPK", "SLOT_TAU", "SLOT_TEMP", "SLOT_LS"]:
        os.environ.pop(k, None)
    os.environ.update(env)
    import Model.nested_memory as NM; importlib.reload(NM)
    torch.manual_seed(0)
    return NM.NestedMemoryLayer(d_model=64, d_mem=32, n_experts=4, n_slots=16, topk=4, n_buffer=8)
A = make({}); B = make({"SLOT_ATTN": "8"})
sd = {k: v for k, v in A.state_dict().items()}
missing = B.load_state_dict(sd, strict=False)
check("only new params missing", set(missing.missing_keys) == {"sq_A.weight", "sq_B.weight", "sk_A.weight", "sk_B.weight"}, missing.missing_keys)
torch.manual_seed(1); x1 = torch.randn(1, 10, 64); x2 = torch.randn(1, 6, 64)
outs = []
for L in (A, B):
    L.reset_memory()
    with torch.no_grad():
        L(x1); L.consolidate(); outs.append(L(x2))
check("step-0 output identical", torch.allclose(outs[0], outs[1], atol=1e-5), float((outs[0] - outs[1]).abs().max()))
check("slot values identical after consolidate", torch.allclose(A.slot_values, B.slot_values, atol=1e-6))
B.reset_memory(); B.keep_grad_state = True
B(x1); B.consolidate()
M, S, V, bx, bs = B._grad_state; B._grad_state = (M * 0, S * 0, V, bx, bs)
y = B(x2); y.sum().backward()
check("sq_B gets grad", B.sq_B.weight.grad is not None and float(B.sq_B.weight.grad.abs().sum()) > 0)
check("sk_B gets grad", B.sk_B.weight.grad is not None and float(B.sk_B.weight.grad.abs().sum()) > 0)
check("last_slot_qn stored", getattr(B, "last_slot_qn", None) is not None and B.last_slot_qn.shape == (1, 6, 64))
# after a perturbation the read changes (projection is live)
with torch.no_grad():
    B.sq_B.weight.normal_(0, 0.5)
B.reset_memory(); B.keep_grad_state = False
with torch.no_grad():
    B(x1); B.consolidate(); y2 = B(x2)
check("projection affects read", not torch.allclose(outs[1], y2, atol=1e-4))
print("\nRESULT:", "ALL PASS" if not FAIL else f"FAIL {FAIL}")
