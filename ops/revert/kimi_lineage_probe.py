import json, struct, re, sys, numpy as np
from huggingface_hub import HfFileSystem
fs = HfFileSystem()
d = json.load(open("kimi_idx.json")); idx = d["idx"]; A, B = "moonshotai/Kimi-K3", "moonshotai/Kimi-K3.1-Pro"
extra = sorted(set(idx[B]) - set(idx[A]))
print("extra in K3.1:", len(extra), sorted({re.sub(r"\d+", "N", k) for k in extra})[:8])
layers = sorted({int(m.group(1)) for k in d["common"] for m in [re.search(r"layers\.(\d+)\.", k)] if m})
print("layers", layers[0], "..", layers[-1])
pick_layers = [layers[int(i * (len(layers) - 1) / 6)] for i in range(7)]
want = []
for k in d["common"]:
    m = re.search(r"layers\.(\d+)\.", k)
    if not m or int(m.group(1)) not in pick_layers or ".experts." in k:
        continue
    want.append(k)
hdr_cache = {}
def header(repo, f):
    if (repo, f) not in hdr_cache:
        with fs.open(f"{repo}/{f}", "rb", block_size=1 << 16) as fh:
            n = struct.unpack("<Q", fh.read(8))[0]; hdr_cache[(repo, f)] = (n, json.loads(fh.read(n)))
    return hdr_cache[(repo, f)]
def read(repo, k):
    f = idx[repo][k]; n, h = header(repo, f); m = h[k]
    if m["dtype"] != "BF16": return None, m
    s, e = m["data_offsets"]
    if e - s > 48 << 20: return None, m
    with fs.open(f"{repo}/{f}", "rb", block_size=1 << 20) as fh:
        fh.seek(8 + n + s); raw = fh.read(e - s)
    return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32), m
rows = []
for k in want:
    a, m = read(A, k)
    if a is None: continue
    b, _ = read(B, k)
    na = float(np.linalg.norm(a)); dd = float(np.linalg.norm(b - a))
    cos = float(a @ b / (na * np.linalg.norm(b) + 1e-30))
    rows.append((k, m["shape"], dd / max(na, 1e-30), cos, float(np.mean(a == b))))
    print(f"{k.replace('language_model.model.',''):55s} {str(m['shape']):18s} rel {100*dd/max(na,1e-30):7.3f}%  cos {cos:.5f}  identical {100*np.mean(a==b):5.1f}%", flush=True)
json.dump(rows, open("kimi_probe.json", "w"))
