"""v8 memory delta (layers 18 + 10, d_mem 256) -> init delta for a narrower/wider memory at other depths.
  python tools/make_x_init.py IN_mem.pt OUT_mem.pt D "dst:src:scale,..."
  e.g. v10x: D=128 map "18:18:1,12:10:1,6:10:0.1,22:18:0.1"  (dst layer 18 = primary key prefix "memory_layer")
Wk/Wv/Wq rows and fast_out columns are cut (D < 256) or grown with small noise (D > 256); M/S restart at zero
(their width also depends on loops/untied, so load_resized re-shapes them); res_scale x scale for quiet new depths."""
import sys
import torch

src_sd = torch.load(sys.argv[1], map_location="cpu")
D = int(sys.argv[3])
pref = lambda l: "memory_layer" if l == "18" else f"memory_layer_{l}"
g = torch.Generator().manual_seed(0)
out = {}
for item in sys.argv[4].split(","):
    dst, src, scale = item.split(":")
    for k, v in src_sd.items():
        head, rest = k.split(".", 1)
        if head != pref(src):
            continue
        t = v.clone()
        if rest in ("M", "S"):
            continue   # fast state: rebuilt as zeros of the new shape by the model
        if rest in ("Wk.weight", "Wv.weight", "Wq.weight"):
            t = t[:D] if D <= t.shape[0] else torch.cat([t, torch.randn(D - t.shape[0], t.shape[1], generator=g) * t.std() * 0.1])
        elif rest == "fast_out.weight":
            t = t[:, :D] if D <= t.shape[1] else torch.cat([t, torch.zeros(t.shape[0], D - t.shape[1])], 1)
        elif rest == "res_scale":
            t = t * float(scale)
        out[f"{pref(dst)}.{rest}"] = t
torch.save(out, sys.argv[2])
print("init:", sorted({k.split(".")[0] for k in out}), sum(v.numel() for v in out.values()))
