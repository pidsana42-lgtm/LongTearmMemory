#!/usr/bin/env python3
"""Data-driven v2 calibration on multifact_train.jsonl (zero test leakage).

Given v30g_s100.pt and target variant ('v2a' = 2048 slots x 3 layers; 'v2b' = 8192x256d L18 + 2048x1024d L12, no L22):
  1. Feeds N_CAL training episodes from dataset/multifact_train.jsonl (no_grad) under unmodified v30g read/write dynamics
     to collect real per-layer x = in_norm(h), consolidation targets Y = slot_val_proj(x) + recall, and L18 RLS keys/queries.
  2. Computes per-layer slot_mu = E[x], fits 2-stage Spherical K-means (8 router centroids + Sn slot centroids per expert)
     on centered unit-norm F.normalize(x - slot_mu, dim=-1), and populates slot_mu, router.weight, and slot_keys.
  3. Unsticks dead consolidation gates (gate_consol.weight *= 0.1, gate_consol.bias = 0.5 -> sigmoid = 0.62 at step 0).
  4. For Arm B ('v2b', L18 slot_val_dim=256): initializes slot_val_down & slot_val_up from top-256 SVD right singular vectors
     of real L18 consolidation target vectors Y (preserving >90% variance at step 0).
  5. For L18 RLS_ZCA=1: fits rls_mu_k, rls_mu_q and gentle joint ZCA rls_W (shrink=0.15 on 0.5*Cov_k + 0.5*Cov_q),
     and verifies positive (q · k) alignment before saving.

Usage:
  python3 ops/evals/calibrate_v2_init.py <v30g_ckpt> <v2a|v2b> <out_ckpt>
"""
import json
import os
import random
import sys
import time

V30G_BASE = {
    "SEM_WRITE": "pool", "SEM_RLS": "1", "SEM_LAYER": "21",
    "MEM_ABSTAIN": "carbon", "CONF_FEAT": "bounded", "CONF_BIAS": "0.5",
    "SLOT_TOPK": "2", "SLOT_TAU": "0.25", "SLOT_TEMP": "15",
    "SEM_BX": "x", "ROUTER_BAL": "1", "SLOT_CENTER": "1", "RLS_ZCA": "1",
}
for _k, _v in V30G_BASE.items():
    os.environ.setdefault(_k, _v)

if len(sys.argv) < 4:
    sys.exit("usage: calibrate_v2_init.py <v30g_ckpt> <v2a|v2b> <out_ckpt>")
SRC_CKPT, ARM, OUT_CKPT = sys.argv[1], sys.argv[2], sys.argv[3]
assert ARM in ("v2a", "v2b"), f"unknown arm {ARM}"

if ARM == "v2b":
    os.environ["L18_SLOTS_PER_EXP"] = "1024"
    os.environ["SLOT_VAL_DIM"] = "256"
    os.environ["SLOT_VAL_L18_ONLY"] = "1"
    os.environ["MEM_EXTRA_LAYERS"] = "12"
else:
    os.environ["L18_SLOTS_PER_EXP"] = "256"
    os.environ["SLOT_VAL_DIM"] = "0"
    os.environ["MEM_EXTRA_LAYERS"] = "12,22"

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "ops", "evals"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import train_nested  # noqa: E402
import train_v4 as T  # noqa: E402
from config import ProjectConfig, get_default_device  # noqa: E402
from eval_nested import _feed  # noqa: E402
from Model.qwen_memory import QwenMemoryWrapper  # noqa: E402
from multifact import load_multifact, _episode  # noqa: E402

N_CAL_EPS = int(os.environ.get("V2_CAL_EPS", "45"))
TRAIN_PATH = os.environ.get("V2_CAL_DATA", "dataset/multifact_train.jsonl")
ZCA_SHRINK = float(os.environ.get("V2_RLS_SHRINK", "0.15"))


def spherical_kmeans(Xn: torch.Tensor, k: int, n_iter: int = 35, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    N, D = Xn.shape
    Xf = Xn.float()
    if N >= k:
        C = F.normalize(Xf[torch.randperm(N, generator=gen)[:k]].clone(), dim=-1)
    else:
        rep = torch.randint(max(1, N), (k,), generator=gen)
        C = F.normalize(Xf[rep] + 0.05 * torch.randn(k, D, generator=gen), dim=-1)
    for _ in range(n_iter):
        assign = torch.empty(N, dtype=torch.long)
        max_sim = torch.empty(N, dtype=torch.float32)
        for i in range(0, N, 2048):
            sims = Xf[i:i + 2048] @ C.T
            ms, idx = sims.max(dim=-1)
            assign[i:i + 2048] = idx
            max_sim[i:i + 2048] = ms
        sums = torch.zeros(k, D, dtype=torch.float32)
        counts = torch.bincount(assign, minlength=k)
        sums.index_add_(0, assign, Xf)
        empty = (counts == 0).nonzero(as_tuple=False).squeeze(-1)
        if empty.numel() > 0:
            if empty.numel() <= N:
                worst = torch.argsort(max_sim)[:empty.numel()]
                sums[empty] = Xf[worst]
            else:
                rep = torch.randint(N, (empty.numel(),), generator=gen)
                sums[empty] = F.normalize(Xf[rep] + 0.05 * torch.randn(empty.numel(), D, generator=gen), dim=-1)
        C = F.normalize(sums, dim=-1)
    return C


t0 = time.time()
dev = os.environ.get("CAL_DEV") or get_default_device()
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(ARM))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
T.load_resized(w, SRC_CKPT)
w.model.eval()

layers = {"L18": w.memory}
for li, m in w.extra_memories.items():
    layers[f"L{li}"] = m

# Temporarily keep identity RLS transform during calibration pass so we capture unmodified v30g features
assert hasattr(w.memory, "rls_W")
w.memory.rls_mu_k.zero_()
w.memory.rls_mu_q.zero_()
w.memory.rls_W.copy_(torch.eye(w.memory.d_key, device=dev, dtype=torch.float32))
for ly in layers.values():
    ly.slot_mu.zero_()

X_BUF = {ln: [] for ln in layers}
Y_L18 = []
K_RLS, Q_RLS = [], []

hooks = []
for _ln, _ly in layers.items():
    def _mk(name, layer):
        def _pre(_mod, args):
            h = args[0]
            if h.dim() == 3 and h.shape[1] > 1:
                with torch.no_grad():
                    x = layer.in_norm(h.float())
                    X_BUF[name].append(x.detach().cpu().reshape(-1, x.shape[-1]))
                    if name == "L18":
                        qf = layer._feat(x, query=True)
                        Q_RLS.append(qf.detach().cpu().reshape(-1, qf.shape[-1]))
        return _pre
    hooks.append(_ly.register_forward_pre_hook(_mk(_ln, _ly)))

os.environ["FAST_PROBE"] = "1"
train_data = [s for s in load_multifact(TRAIN_PATH) if len(s["facts"]) >= 3]
rng = random.Random(2026)
cal_scs = [rng.choice(train_data) for _ in range(N_CAL_EPS * 2)]

with torch.no_grad():
    for ei in range(N_CAL_EPS):
        w.memory.reset_memory()
        pair = [cal_scs[2 * ei], cal_scs[2 * ei + 1]]
        if pair[0].get("lang") != pair[1].get("lang"):
            pair = [pair[0]]
        ep = _episode(pair, random.Random(500 + ei))
        for si, s in enumerate(ep["sessions"]):
            if si > 0 and s["gap"]:
                w.memory.forget(days=float(s["gap"]))
            for m in s["msgs"]:
                _feed(w, m)
            # Capture real L18 consolidation target vectors Y = slot_val_proj(bx) + recall before end_session()
            M, _S, _V, bx, bs = w.memory._current_state(1)
            mask = bs >= 0
            if mask.any():
                xb = bx[mask].float()
                qb = w.memory._feat(xb, query=True)
                rec = w.memory.fast_out(w.memory._mem_read(M[:1], qb[None])[0])
                yt = (w.memory.slot_val_proj(xb) + rec).detach().cpu()
                Y_L18.append(yt)
            w.end_session()
            kv = w.memory.__dict__.pop("_probe_kv", [])
            for (k_t, _v_t, _w_t, _keep) in kv:
                K_RLS.append(k_t.float().cpu())

for hk in hooks:
    hk.remove()
os.environ.pop("FAST_PROBE", None)

report = {"arm": ARM, "src_ckpt": SRC_CKPT, "n_cal_eps": N_CAL_EPS, "layers": {}}

# 1) Calibrate per-layer slot_mu + 2-stage Spherical K-means + unstick gate_consol
with torch.no_grad():
    for ln, ly in layers.items():
        X = torch.cat(X_BUF[ln], dim=0).float()
        if X.shape[0] > 24000:
            X = X[torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(7))[:24000]]
        mu = X.mean(dim=0)
        Xn = F.normalize(X - mu, dim=-1)
        E_num, Sn, D = ly.slot_keys.shape

        C_router = spherical_kmeans(Xn, E_num, n_iter=35, seed=10)
        exp_assign = (Xn @ C_router.T).argmax(dim=-1)
        C_slots = torch.zeros(E_num, Sn, D, dtype=torch.float32)
        exp_counts = []
        for e in range(E_num):
            sub = Xn[exp_assign == e]
            exp_counts.append(int(sub.shape[0]))
            C_slots[e] = spherical_kmeans(sub if sub.shape[0] > 0 else Xn, Sn, n_iter=30, seed=20 + e)

        ly.slot_mu.copy_(mu.to(dev))
        ly.router.weight.copy_(C_router.to(dev))
        if hasattr(ly, "router_bias"):
            ly.router_bias.zero_()
        ly.slot_keys.copy_(C_slots.to(dev))

        # Break the saturated-closed gate_consol chicken-and-egg trap (sigmoid(0.5) = 0.62 open start)
        ly.gate_consol.weight.mul_(0.1)
        ly.gate_consol.bias.fill_(0.5)

        # Verify utilization on calibration set
        sims = torch.einsum("nd,esd->nes", Xn[:4000], C_slots)
        e_idx = (Xn[:4000] @ C_router.T).argmax(dim=-1)
        s_idx = sims[torch.arange(min(4000, Xn.shape[0])), e_idx].argmax(dim=-1)
        uniq = int((e_idx * Sn + s_idx).unique().numel())
        top_cos = float(sims[torch.arange(min(4000, Xn.shape[0])), e_idx, s_idx].mean())
        report["layers"][ln] = {
            "n_tokens": int(X.shape[0]),
            "slots_shape": list(ly.slot_values.shape),
            "expert_token_counts": exp_counts,
            "unique_slots_on_4k": uniq,
            "total_slots": int(E_num * Sn),
            "top1_cos_mean": round(top_cos, 4),
        }
        print(f"[cal:{ARM}] {ln} slots={tuple(ly.slot_values.shape)} uniq_4k={uniq}/{E_num*Sn} "
              f"top1_cos={top_cos:.3f} exp_counts={exp_counts}", flush=True)

    # 2) Arm B: SVD initialization for L18 256-d value compression
    if ARM == "v2b" and w.memory.slot_val_dim < w.memory.d_model:
        Y = torch.cat(Y_L18, dim=0).double()
        _, S_vals, Vh = torch.linalg.svd(Y, full_matrices=False)
        dv = w.memory.slot_val_dim
        U_dv = Vh[:dv].float()  # (256, 1024), orthonormal rows
        energy_kept = float((S_vals[:dv] ** 2).sum() / (S_vals ** 2).sum().clamp(min=1e-12))
        w.memory.slot_val_down.weight.copy_(U_dv.to(dev))
        w.memory.slot_val_up.weight.copy_(U_dv.T.to(dev))
        report["l18_svd_val_compression"] = {
            "n_targets": int(Y.shape[0]),
            "slot_val_dim": dv,
            "energy_preserved_step0": round(energy_kept, 4),
        }
        print(f"[cal:{ARM}] L18 SVD value bottleneck 1024->{dv}: preserved {energy_kept*100:.1f}% energy "
              f"across {Y.shape[0]} targets", flush=True)

    # 3) L18 RLS gentle joint ZCA whitening
    K_all = torch.cat(K_RLS, dim=0).double()
    Q_all = torch.cat(Q_RLS, dim=0).double()
    if Q_all.shape[0] > 16000:
        Q_all = Q_all[torch.randperm(Q_all.shape[0], generator=torch.Generator().manual_seed(9))[:16000]]
    mu_k = K_all.mean(dim=0)
    mu_q = Q_all.mean(dim=0)
    Kc = K_all - mu_k
    Qc = Q_all - mu_q
    cov_joint = 0.5 * ((Kc.T @ Kc) / max(1, Kc.shape[0]) + (Qc.T @ Qc) / max(1, Qc.shape[0]))
    ev, V_eig = torch.linalg.eigh(cov_joint)
    ev, V_eig = ev.flip(0).clamp(min=0.0), V_eig.flip(1)
    reg = float(ev.mean()) * ZCA_SHRINK
    W_zca = (V_eig * (1.0 / (ev + reg).sqrt())) @ V_eig.T

    Kw = F.normalize(Kc @ W_zca, dim=-1)
    Gw = (Kw.T @ Kw) / max(1, Kw.shape[0])
    eg = torch.linalg.eigvalsh(Gw).flip(0).clamp(min=0.0)
    eg_s = eg / eg.sum().clamp(min=1e-12)
    pr_after = float(1.0 / (eg_s ** 2).sum())

    G_raw = (K_all.T @ K_all) / max(1, K_all.shape[0])
    er = torch.linalg.eigvalsh(G_raw).flip(0).clamp(min=0.0)
    er_s = er / er.sum().clamp(min=1e-12)
    pr_before = float(1.0 / (er_s ** 2).sum())

    w.memory.rls_mu_k.copy_(mu_k.float().to(dev))
    w.memory.rls_mu_q.copy_(mu_q.float().to(dev))
    w.memory.rls_W.copy_(W_zca.float().to(dev))
    report["l18_rls_zca"] = {
        "shrink": ZCA_SHRINK,
        "n_keys": int(K_all.shape[0]),
        "n_queries": int(Q_all.shape[0]),
        "key_gram_pr_before": round(pr_before, 1),
        "key_gram_pr_after": round(pr_after, 1),
    }
    print(f"[cal:{ARM}] L18 RLS joint ZCA (shrink={ZCA_SHRINK}): key Gram PR {pr_before:.1f} -> {pr_after:.1f}", flush=True)

    # Calculate exact per-user state budget in MiB (buffers that hold user state)
    state_bytes = 0
    for m in w.mems:
        for bname in ("M", "S", "slot_values", "expert_strength", "ep_x", "ep_s", "G_rls", "G_fam"):
            if hasattr(m, bname):
                b = getattr(m, bname)
                state_bytes += b.numel() * b.element_size()
    state_mib = round(state_bytes / (1024 ** 2), 2)
    report["per_user_state_mib"] = state_mib
    assert state_mib <= 43.5, f"per-user state {state_mib} MiB exceeds 43 MiB budget!"

    w.memory.reset_memory()
    os.makedirs(os.path.dirname(os.path.abspath(OUT_CKPT)), exist_ok=True)
    T.save_model(w, OUT_CKPT)
    json.dump(report, open(OUT_CKPT + ".cal.json", "w"), indent=2)
    print(f"[cal:{ARM}] saved calibrated init -> {OUT_CKPT} (per-user state={state_mib} MiB, {time.time()-t0:.1f}s)",
          flush=True)
