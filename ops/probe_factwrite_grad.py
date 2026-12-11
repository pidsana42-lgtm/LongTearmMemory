# Diagnose Wk gradient blow-up in fact_write: pooled context is all-zero at t=0 -> F.normalize(0) has grad ~1/eps
import sys, torch
sys.path.insert(0, '.'); sys.path.insert(0, 'agy_lab/v11_keyfix')
from test_keyfix_cpu import make_pair

def run(heads, loops, poly, T=10):
    layer, _ = make_pair(poly_dim=poly, fact_write=True, mem_heads=heads, mem_loops=loops, seed=7)
    layer.reset_memory(); layer.online_update = True; layer.keep_grad_state = True
    torch.manual_seed(1)
    hw = torch.randn(1, T, 64); hq = torch.randn(1, 6, 64)
    layer(hw); layer.consolidate(); layer.online_update = False
    layer(hq).pow(2).sum().backward()
    g = {n: p.grad for n, p in layer.named_parameters() if p.grad is not None}
    wk = g['Wk.weight']; others = torch.stack([v.norm() for n, v in g.items() if n != 'Wk.weight' and torch.isfinite(v).all()])
    total = torch.sqrt(sum(v.norm()**2 for v in g.values() if torch.isfinite(v).all()))
    print(f"heads={heads} loops={loops} poly={poly}: Wk nan={torch.isnan(wk).any().item()} Wk|g|={wk.norm().item():.3e} "
          f"median other |g|={others.median().item():.3e}  Wk share of total norm={(wk.norm()/total).item() if torch.isfinite(wk).all() else float('nan'):.4f}")

for heads in (1, 2):
    for loops in (0, 2):
        for poly in (0, 8):
            run(heads, loops, poly)
