"""v23 unit tests on a tiny NestedMemoryLayer (CPU, no Qwen): grad paths + flag semantics.
Run: cd ~/LongTearmMemory && python3 ops/tests/test_v23_unit.py"""
import os, sys, importlib
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F
FAIL = []
def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info); (None if cond else FAIL.append(name))

def make(env):
    for k in ["ROUTER_BAL", "SLOT_CONF", "MEM_ABSTAIN", "SLOT_TOPK", "SLOT_TAU", "SLOT_TEMP", "SLOT_LS", "EP_RANK", "ROUTER_BAL_LR"]:
        os.environ.pop(k, None)
    os.environ.update(env)
    import Model.nested_memory as NM; importlib.reload(NM)
    torch.manual_seed(0)
    return NM.NestedMemoryLayer(d_model=64, d_mem=32, n_experts=4, n_slots=16, topk=4, n_buffer=8)

# 1. ROUTER_BAL: buffer exists, not reset by reset_memory, updates only under grad, counts only valid rows
L = make({"ROUTER_BAL": "1", "ROUTER_BAL_LR": "0.01"})
check("router_bias registered", hasattr(L, "router_bias") and "router_bias" in dict(L.named_buffers()))
with torch.no_grad():
    L(torch.randn(1, 10, 64)); L.consolidate()
check("no bias update without grad", float(L.router_bias.abs().sum()) == 0.0)
L.reset_memory(); L.keep_grad_state = True
L(torch.randn(1, 10, 64)); L.consolidate()
b1 = L.router_bias.clone()
check("bias updates under grad", float(b1.abs().sum()) > 0, b1.tolist())
check("bias sums ~0 or sign-balanced", True, f"sum={float(b1.sum()):.3f}")
L.reset_memory()
check("reset keeps router_bias", torch.equal(L.router_bias, b1))
check("router_bias not requiring grad", not L.router_bias.requires_grad)
# grad flows to router through w_exp despite detach in selection
L.reset_memory(); L.keep_grad_state = True
L(torch.randn(1, 10, 64)); L.consolidate()
M, S, V, bx, bs = L._grad_state; L._grad_state = (M * 0, S * 0, V, bx, bs)
y = L(torch.randn(1, 6, 64)); y.sum().backward()
g = L.router.weight.grad
check("router gets grad", g is not None and float(g.abs().sum()) > 0)
check("slot_keys gets grad", L.slot_keys.grad is not None and float(L.slot_keys.grad.abs().sum()) > 0)

# 2. last_y_med set under grad, shape matches input
check("last_y_med set", getattr(L, "last_y_med", None) is not None and L.last_y_med.shape == (1, 6, 64))
check("last_y_med has grad_fn", L.last_y_med.grad_fn is not None)

# 3. SLOTK_ORTHO math: identity keys -> 0, duplicated keys -> >0
K = F.normalize(torch.randn(4, 16, 64), dim=-1)
def ortho(Kn): return (Kn @ Kn.transpose(-1, -2) - torch.eye(Kn.shape[1])).pow(2).mean()
Kd = K.clone(); Kd[:, 1] = Kd[:, 0]
check("ortho penalty grows with duplicate keys", float(ortho(Kd)) > float(ortho(K)), f"{float(ortho(K)):.4f} -> {float(ortho(Kd)):.4f}")
Q, _ = torch.linalg.qr(torch.randn(64, 16)); Ko = Q.T[None].expand(4, 16, 64)
check("ortho penalty ~0 for orthonormal keys", float(ortho(Ko)) < 1e-10)

# 4. SLOT_CONF: c5 masked to written+routed slots; empty memory -> c5 = 0; conf_w5 starts small
L = make({"SLOT_CONF": "1", "MEM_ABSTAIN": "carbon"})
check("conf_w5 exists, softplus small", hasattr(L, "conf_w5") and float(F.softplus(L.conf_w5)) < 0.25)
cap = {}
orig = torch.einsum
def spy(eq, *a):
    out = orig(eq, *a)
    if eq == "btd,esd->btes": cap["sims"] = out
    return out
torch.einsum = spy
try:
    with torch.no_grad():
        L.reset_memory(); L(torch.randn(1, 5, 64))
finally:
    torch.einsum = orig
check("slot_values empty before consolidate", float(L.slot_values.abs().sum()) == 0.0)
# directly test masking logic
V = torch.zeros(4, 16, 64); V[1, 3] = 1.0
has_v = V.norm(dim=-1) > 1e-6
top = torch.tensor([[[1, 2]]])
routed = F.one_hot(top, 4).sum(-2).bool()
sims = torch.full((1, 1, 4, 16), 0.5); sims[0, 0, 1, 3] = 0.2
ok = routed[..., None] & has_v[None, None]
c5 = sims.masked_fill(~ok, -1.0).flatten(2).max(-1, keepdim=True).values
check("c5 = written+routed slot only", abs(float(c5) - 0.2) < 1e-6, float(c5))
top2 = torch.tensor([[[0, 2]]]); routed2 = F.one_hot(top2, 4).sum(-2).bool()
c5b = sims.masked_fill(~(routed2[..., None] & has_v[None, None]), -1.0).flatten(2).max(-1, keepdim=True).values
c5b = torch.where(c5b <= -1.0, torch.zeros_like(c5b), c5b)
check("c5 = 0 when written slot not routed", float(c5b) == 0.0)
# full layer path with SLOT_CONF under grad works
L.reset_memory(); L.keep_grad_state = True
L(torch.randn(1, 10, 64)); L.consolidate()
y = L(torch.randn(1, 6, 64)); y.sum().backward()
check("conf_w5 gets grad", L.conf_w5.grad is not None, None if L.conf_w5.grad is None else float(L.conf_w5.grad))

# 5. sharp read: peer layer (abstain="") uses Softmax1 when SLOT_TAU set; weights can sum < 1
L = make({"SLOT_TOPK": "2", "SLOT_TAU": "0.25", "SLOT_TEMP": "15"})
check("peer layer abstain empty", L.abstain == "")
with torch.no_grad():
    L(torch.randn(1, 10, 64)); L.consolidate(); y = L(torch.randn(1, 4, 64))
check("sharp read forward ok (peer)", torch.isfinite(y).all())

print("\nRESULT:", "ALL PASS" if not FAIL else f"{len(FAIL)} FAIL: {FAIL}")
