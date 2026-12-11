"""v8 memory delta (layers 18 + 10, d_mem 256) -> v9big init delta (layers 18 + 12 + 22).
  memory_layer.*    <- v8 memory_layer.*       (d_mem 256 -> D here: old block kept, new Wk/Wv/Wq rows random at 0.1x std,
                                                new fast_out columns zero -> starts exactly as v8 at layer 18)
  memory_layer_12.* <- v8 memory_layer_10.*    (same role, two layers deeper)
  memory_layer_22.* <- v8 memory_layer.*       copy, injection scale res_scale x0.1 so the new depth starts quiet
  python tools/make_v9big_init.py IN_mem.pt OUT_mem.pt"""
import sys
import torch

sd = torch.load(sys.argv[1], map_location="cpu")
out = {}
for k, v in sd.items():
    head, rest = k.split(".", 1)
    if head == "memory_layer":
        out[k] = v.clone()
        t = v.clone()
        if rest == "res_scale":
            t = t * 0.1
        out["memory_layer_22." + rest] = t
    elif head == "memory_layer_10":
        out["memory_layer_12." + rest] = v.clone()
    else:
        out[k] = v
D = int(sys.argv[3]) if len(sys.argv) > 3 else 512   # new d_mem; grow here (not in load_resized) so the new rows are SMALL and the start stays ~ v8
g = torch.Generator().manual_seed(0)
for k in list(out):
    v = out[k]
    if k.endswith((".M", ".S")):
        out[k] = torch.zeros(D, D + (v.shape[1] - v.shape[0]), dtype=v.dtype)   # (d_mem, d_mem + poly^2)
    elif k.endswith((".Wk.weight", ".Wv.weight", ".Wq.weight")):
        new = torch.randn(D - v.shape[0], v.shape[1], generator=g) * v.float().std() * 0.1
        out[k] = torch.cat([v, new.to(v.dtype)], 0)
    elif k.endswith(".fast_out.weight"):
        out[k] = torch.cat([v, torch.zeros(v.shape[0], D - v.shape[1], dtype=v.dtype)], 1)
torch.save(out, sys.argv[2])
print("v9big init:", sorted({k.split(".")[0] for k in out}), sum(v.numel() for v in out.values()))
