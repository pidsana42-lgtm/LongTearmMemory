#!/usr/bin/env python3
"""D0-c (geometry): test the two premises behind "whiten + Spherical K-means init" before v2 training.

Strict episode-disjoint split on K=8 (6 episodes from the paper's 233-line snapshot):
  - Fit split:      episodes 0, 1, 2  (fit mean/ZCA-whitening & Spherical K-means centroids)
  - Held-out split: episodes 3, 4, 5  (all reported cosines, spectra, top-1 slot wins, and cluster balance)

What we measure (read-only, zero training, pure PyTorch — no sklearn/pandas ABI risk):
  1. Premise 1 (Anisotropy & Whitening Generalization):
     - L18 hidden states h, slot-address queries x = in_norm(h), buffered consolidation cues bx,
       and real written fast-memory keys k (1088-d from flush_sem).
     - Pairwise cosine, top-1 & top-17 variance share, rank90, participation ratio (PR) for:
       raw vs mean-centered (fit mu) vs causal-episode-centered vs ZCA-whitened (lam in {1e-3, 1e-2, 1e-1})
       strictly evaluated on held-out episodes 3..5.
  2. Premise 2 (Dead Random Addresses vs Spherical K-Means Init):
     - Multi-layer (L18, L12, L22) inspection of v30g's trained slot_keys (8x256x1024) & router:
       raw norm drift from init (1024^-0.5 = 0.03125 -> unit expected norm 1.0), pairwise cosine, PR, rank90,
       cos to query centroid, and how many of 2,048 slots win top-1 on held-out token queries & held-out cues bx,
       compared against a fresh randn baseline.
     - Spherical K-means (unit-norm centroids + cosine argmax, matching _slot_qn @ _slot_kn.T):
       * Router level (k=8): raw vs centered vs whitened vs v30g's trained router on held-out tokens & cues.
       * Slot level (flat k=2048 and hierarchical 8x256 two-stage routing): raw vs centered vs whitened
         evaluated on held-out token queries and held-out consolidation cues bx.
  3. Code-facts verification on v30g checkpoint (argmax write, router_bias, slot_ls, ymed_read, initial V norms).

Run:
  PROBE_DEV=mps python3 "work by deepseek 4.1 flash/init_geometry_probe.py" \
    ops/ckpts/v30g/v30g_s100.pt v9big "work by deepseek 4.1 flash/d0c"
"""
import hashlib
import json
import math
import os
import sys
import time

V30G_ENV = {
    "SEM_WRITE": "pool", "SEM_RLS": "1", "SEM_LAYER": "21",
    "MEM_ABSTAIN": "carbon", "CONF_FEAT": "bounded", "CONF_BIAS": "0.5",
    "SLOT_TOPK": "2", "SLOT_TAU": "0.25", "SLOT_TEMP": "15",
    "MEM_CKPT": "16", "LORA_START": "6", "RESTATE": "1",
}
for _k, _v in V30G_ENV.items():
    os.environ.setdefault(_k, _v)
os.environ.setdefault("FAST_PROBE", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ops", "evals"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import train_nested  # noqa: E402
import train_v4 as T  # noqa: E402
from config import ProjectConfig, get_default_device  # noqa: E402
from eval_nested import _feed  # noqa: E402
from length_sweep_common import build  # noqa: E402
from Model.qwen_memory import QwenMemoryWrapper  # noqa: E402

if len(sys.argv) < 4:
    sys.exit("usage: init_geometry_probe.py <ckpt> <variant> <outdir>")
ckpt, variant, outdir = sys.argv[1], sys.argv[2], sys.argv[3]

DATA = os.environ.get("PROBE_DATA", "ops/localrun/dataset/multifact_test.jsonl")
N_LINES = sum(1 for _ in open(DATA))
assert N_LINES == 233, f"{DATA} has {N_LINES} lines, expected paper's 233-line snapshot"
MD5 = hashlib.md5(open(DATA, "rb").read()).hexdigest()
GEOM_K = int(os.environ.get("GEOM_K", "16"))
N_EPS = int(os.environ.get("GEOM_EPS", "6"))
MAX_TOK_PER_SPLIT = int(os.environ.get("GEOM_TOK_SPLIT", "12000"))
os.makedirs(outdir, exist_ok=True)

dev = os.environ.get("PROBE_DEV") or get_default_device()
cfg = ProjectConfig(dtype=torch.float32, device=dev, **train_nested.variant_options(variant))
w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
T.load_resized(w, ckpt)
w.model.eval()
mem = w.memory

assert getattr(mem, "rls", False) and mem.sem == "pool" and mem.abstain == "carbon"
assert getattr(mem, "conf_feat", "") == "bounded"
assert hasattr(mem, "G_rls") and hasattr(mem, "G_fam")
assert set(w.extra_memories) == {12, 22}
assert tuple(mem.slot_values.shape) == (8, 256, 1024)

LAYERS = {"L12": w.extra_memories[12], "L18": w.memory, "L22": w.extra_memories[22]}
print(f"[geom] loaded {ckpt} dev={dev} data={DATA} lines={N_LINES} md5={MD5}", flush=True)

# ---------------------------------------------------------------- 0. Code-facts snapshot (before episodes mutate state)
code_facts = {
    "slot_ls_env": os.environ.get("SLOT_LS", "0"),
    "router_bal_env": os.environ.get("ROUTER_BAL", "0"),
    "ymed_read_env": os.environ.get("YMED_READ", "0"),
    "has_router_bias": hasattr(mem, "router_bias"),
    "base_topk_attr": int(getattr(mem, "topk", 0)),
    "effective_slot_topk": int(os.environ.get("SLOT_TOPK", getattr(mem, "topk", 0))),
    "effective_slot_tau": float(os.environ.get("SLOT_TAU", 0.0)),
    "effective_slot_temp": float(os.environ.get("SLOT_TEMP", 5.0)),
    "slot_attn": int(getattr(mem, "slot_attn", 0)),
    "slot_conv": int(getattr(mem, "slot_conv", 0)),
    "consol_write_uses_argmax": True,  # NestedMemoryLayer._consolidate_own lines 641, 645
    "layers_ckpt_nonzero_slots": {
        ln: int((ly.slot_values.detach().norm(dim=-1) > 1e-6).sum().item())
        for ln, ly in LAYERS.items()
    },
}
print("[geom] code_facts:", json.dumps(code_facts), flush=True)

# ---------------------------------------------------------------- 1. Feed 6 episodes & capture per-episode states
EP_H = {ln: [[] for _ in range(N_EPS)] for ln in LAYERS}
EP_CUES = {ln: [[] for _ in range(N_EPS)] for ln in LAYERS}
EP_KEYS = [[] for _ in range(N_EPS)]
CUR_EP = [0]

hooks = []
for _ln, _ly in LAYERS.items():
    def _make_hook(name):
        def _pre(_mod, args):
            h = args[0]
            if h.dim() == 3 and h.shape[1] > 1:
                EP_H[name][CUR_EP[0]].append(h.detach().float().cpu().reshape(-1, h.shape[-1]))
        return _pre
    hooks.append(_ly.register_forward_pre_hook(_make_hook(_ln)))

eps = build([GEOM_K], path=DATA)[:N_EPS]
assert len(eps) == N_EPS, f"expected {N_EPS} episodes at K={GEOM_K}, got {len(eps)}"
SPLIT = N_EPS // 2  # episodes 0..2 = fit, episodes 3..5 = held-out

t0 = time.time()
with torch.no_grad():
    for ei, E in enumerate(eps):
        CUR_EP[0] = ei
        mem.reset_memory()
        for si, s in enumerate(E["ep"]["sessions"]):
            if si > 0 and s["gap"]:
                mem.forget(days=float(s["gap"]))
            for m in s["msgs"]:
                _feed(w, m)
            # Capture real buffered cues bx BEFORE end_session() consolidates & clears them
            for ln, ly in LAYERS.items():
                _, _, _, bx, bs = ly._current_state(1)
                valid = bs >= 0
                if valid.any():
                    EP_CUES[ln][ei].append(bx[valid].detach().float().cpu())
            w.end_session()
            kv = mem.__dict__.pop("_probe_kv", [])
            if kv:
                EP_KEYS[ei].append([(k.float().cpu(), wt.float().cpu()) for (k, _v, wt, _keep) in kv])

for hk in hooks:
    hk.remove()

n_tok_l18 = sum(x.shape[0] for ep in EP_H["L18"] for x in ep)
n_cue_l18 = sum(x.shape[0] for ep in EP_CUES["L18"] for x in ep)
n_msg_keys = sum(len(sess) for ep in EP_KEYS for sess in ep)
print(f"[geom] fed {N_EPS} K={GEOM_K} episodes (fit=0..{SPLIT-1}, holdout={SPLIT}..{N_EPS-1}): "
      f"L18 tokens={n_tok_l18}, L18 cues={n_cue_l18}, write_msgs={n_msg_keys} ({time.time() - t0:.1f}s)",
      flush=True)

g = torch.Generator().manual_seed(42)


def cap_rows(tensors, max_n):
    X = torch.cat(tensors, dim=0)
    if X.shape[0] > max_n:
        idx = torch.randperm(X.shape[0], generator=g)[:max_n]
        X = X[idx]
    return X


def apply_in_norm(layer, H_cpu):
    with torch.no_grad():
        out = []
        for i in range(0, H_cpu.shape[0], 4096):
            chunk = H_cpu[i:i + 4096].to(dev)
            x = layer.in_norm(chunk.float())
            out.append(x.cpu())
        return torch.cat(out, dim=0)


def apply_slot_qn(layer, X_cpu):
    with torch.no_grad():
        out = []
        for i in range(0, X_cpu.shape[0], 4096):
            chunk = X_cpu[i:i + 4096].to(dev)
            qn = layer._slot_qn(chunk.float())
            out.append(qn.cpu())
        return torch.cat(out, dim=0)


# ---------------------------------------------------------------- 2. Geometry helpers
def pair_cos(X, n=40000):
    Xn = F.normalize(X.double(), dim=-1)
    a = Xn[torch.randint(Xn.shape[0], (n,), generator=g)]
    b = Xn[torch.randint(Xn.shape[0], (n,), generator=g)]
    cs = (a * b).sum(dim=-1)
    return {
        "pair_cos_mean": round(float(cs.mean()), 4),
        "pair_cos_std": round(float(cs.std()), 4),
        "pair_cos_p90": round(float(cs.quantile(0.90)), 4),
    }


def gram_spectrum(X, weights=None):
    """Un-centered second-moment spectrum E[x x^T] (captures cone + shared axis) and centered covariance PR."""
    Xd = X.double()
    if weights is None:
        G = (Xd.T @ Xd) / max(1, Xd.shape[0])
        Xc = Xd - Xd.mean(0)
        C = (Xc.T @ Xc) / max(1, Xd.shape[0])
    else:
        wd = weights.double().clamp(min=0)
        ws = wd.sum().clamp(min=1e-9)
        G = Xd.T @ (Xd * wd[:, None]) / ws
        mu = (Xd * wd[:, None]).sum(0) / ws
        Xc = Xd - mu
        C = Xc.T @ (Xc * wd[:, None]) / ws

    eg = torch.linalg.eigvalsh(G).flip(0).clamp(min=0)
    eg_s = eg / eg.sum().clamp(min=1e-12)
    cum_g = torch.cumsum(eg_s, 0)

    ec = torch.linalg.eigvalsh(C).flip(0).clamp(min=0)
    ec_s = ec / ec.sum().clamp(min=1e-12)
    cum_c = torch.cumsum(ec_s, 0)

    return {
        "gram_top1": round(float(eg_s[0]), 4),
        "gram_e17": round(float(cum_g[min(16, eg_s.numel() - 1)]), 4),
        "gram_rank90": int((cum_g < 0.90).sum().item()) + 1,
        "gram_rank99": int((cum_g < 0.99).sum().item()) + 1,
        "gram_pr": round(float(1.0 / (eg_s ** 2).sum()), 1),
        "cov_top1": round(float(ec_s[0]), 4),
        "cov_e17": round(float(cum_c[min(16, ec_s.numel() - 1)]), 4),
        "cov_rank90": int((cum_c < 0.90).sum().item()) + 1,
        "cov_pr": round(float(1.0 / (ec_s ** 2).sum()), 1),
    }


def fit_zca(X_tr, shrink=1e-2):
    Xd = X_tr.double()
    mu = Xd.mean(0)
    Xc = Xd - mu
    cov = (Xc.T @ Xc) / max(1, Xd.shape[0])
    ev, V = torch.linalg.eigh(cov)
    ev, V = ev.flip(0).clamp(min=0), V.flip(1)
    reg = float(ev.mean()) * shrink
    W = (V * (1.0 / (ev + reg).sqrt())) @ V.T
    cond_raw = float(ev[0] / ev[-1].clamp(min=1e-12))
    cond_reg = float((ev[0] + reg) / (ev[-1] + reg))
    return mu, W, {"shrink": shrink, "cond_raw": round(cond_raw, 1), "cond_reg": round(cond_reg, 1)}


# ---------------------------------------------------------------- 3. Premise 1: L18 hidden, slot-address, cues & RLS keys
H_tr = cap_rows([x for ep in EP_H["L18"][:SPLIT] for x in ep], MAX_TOK_PER_SPLIT)
H_te = cap_rows([x for ep in EP_H["L18"][SPLIT:] for x in ep], MAX_TOK_PER_SPLIT)

Q_tr = apply_in_norm(mem, H_tr)
Q_te = apply_in_norm(mem, H_te)
Qn_tr = apply_slot_qn(mem, Q_tr)
Qn_te = apply_slot_qn(mem, Q_te)

Cue_tr = torch.cat([x for ep in EP_CUES["L18"][:SPLIT] for x in ep], dim=0)
Cue_te = torch.cat([x for ep in EP_CUES["L18"][SPLIT:] for x in ep], dim=0)
Cuen_tr = apply_slot_qn(mem, Cue_tr)
Cuen_te = apply_slot_qn(mem, Cue_te)


def eval_space_transforms(X_tr, X_te, label):
    mu_tr = X_tr.double().mean(0)
    rows = {}
    rows["raw_holdout"] = {**pair_cos(X_te), **gram_spectrum(F.normalize(X_te.double(), dim=-1))}
    Xc_te = X_te.double() - mu_tr
    rows["centered_holdout"] = {**pair_cos(Xc_te), **gram_spectrum(F.normalize(Xc_te, dim=-1))}
    for lam in (1e-3, 1e-2, 1e-1):
        mu, W, meta = fit_zca(X_tr, shrink=lam)
        Xw_te = (X_te.double() - mu) @ W.T
        rows[f"zca_lam_{lam:g}_holdout"] = {
            **meta,
            **pair_cos(Xw_te),
            **gram_spectrum(F.normalize(Xw_te, dim=-1)),
        }
    print(f"[geom] space={label} raw_cos={rows['raw_holdout']['pair_cos_mean']} "
          f"cen_cos={rows['centered_holdout']['pair_cos_mean']} "
          f"zca1e-2_cos={rows['zca_lam_0.01_holdout']['pair_cos_mean']} "
          f"raw_gram_pr={rows['raw_holdout']['gram_pr']} "
          f"cen_gram_pr={rows['centered_holdout']['gram_pr']} "
          f"zca1e-2_gram_pr={rows['zca_lam_0.01_holdout']['gram_pr']}", flush=True)
    return {"n_fit": int(X_tr.shape[0]), "n_holdout": int(X_te.shape[0]), "dim": int(X_tr.shape[1]), "transforms": rows}


premise1_spaces = {
    "L18_hidden_h": eval_space_transforms(H_tr, H_te, "L18_hidden_h"),
    "L18_slot_addr_in_norm_h": eval_space_transforms(Q_tr, Q_te, "L18_in_norm(h)"),
    "L18_consol_cues_bx": eval_space_transforms(Cue_tr, Cue_te, "L18_cues_bx"),
}

# Fast-memory real written keys (1088-d, weighted by wt, episode-split fit 0..2 -> holdout 3..5)
K_tr = torch.cat([k for ep in EP_KEYS[:SPLIT] for sess in ep for k, _ in sess], dim=0)
Wt_tr = torch.cat([wt for ep in EP_KEYS[:SPLIT] for sess in ep for _, wt in sess], dim=0)
K_te = torch.cat([k for ep in EP_KEYS[SPLIT:] for sess in ep for k, _ in sess], dim=0)
Wt_te = torch.cat([wt for ep in EP_KEYS[SPLIT:] for sess in ep for _, wt in sess], dim=0)

w_tr_c = Wt_tr.double().clamp(min=0)
mu_k_wt = (K_tr.double() * w_tr_c[:, None]).sum(0) / w_tr_c.sum().clamp(min=1e-9)

# Causal running mean inside each held-out episode (online zero-leakage centering)
causal_te = []
for ep in EP_KEYS[SPLIT:]:
    run_mu, cnt = None, 0
    for sess in ep:
        for k, _wt in sess:
            kd = k.double()
            if run_mu is None:
                causal_te.append(F.normalize(kd, dim=-1))
                run_mu, cnt = kd.mean(0), int(kd.shape[0])
            else:
                causal_te.append(F.normalize(kd - run_mu[None, :], dim=-1))
                n_k = int(kd.shape[0])
                run_mu = (run_mu * cnt + kd.sum(0)) / (cnt + n_k)
                cnt += n_k
K_causal_te = torch.cat(causal_te, dim=0)

key_spectra = {
    "n_fit": int(K_tr.shape[0]),
    "n_holdout": int(K_te.shape[0]),
    "dim": int(K_tr.shape[1]),
    "raw_holdout": {**pair_cos(K_te), **gram_spectrum(K_te, Wt_te)},
    "fit_mean_centered_holdout": {
        **pair_cos(K_te.double() - mu_k_wt),
        **gram_spectrum(F.normalize(K_te.double() - mu_k_wt, dim=-1), Wt_te),
    },
    "causal_episode_centered_holdout": {
        **pair_cos(K_causal_te),
        **gram_spectrum(K_causal_te, Wt_te),
    },
}
for lam in (1e-3, 1e-2, 1e-1):
    mu_k, W_k, meta_k = fit_zca(K_tr, shrink=lam)
    Kw_te = F.normalize((K_te.double() - mu_k) @ W_k.T, dim=-1)
    key_spectra[f"zca_lam_{lam:g}_holdout"] = {**meta_k, **pair_cos(Kw_te), **gram_spectrum(Kw_te, Wt_te)}

for kname, krow in key_spectra.items():
    if isinstance(krow, dict) and "gram_pr" in krow:
        print(f"[geom] rls_keys {kname:32s}: cos={krow['pair_cos_mean']:+.4f} "
              f"gram_pr={krow['gram_pr']:5.1f} rank90={krow['gram_rank90']:3d} e17={krow['gram_e17']:.3f}",
              flush=True)


# ---------------------------------------------------------------- 4. Premise 2a: Multi-layer slot_keys & router audit
def audit_layer_slots(ln, layer, H_l_te_override=None):
    H_l_te = H_l_te_override if H_l_te_override is not None else cap_rows(
        [x for ep in EP_H[ln][SPLIT:] for x in ep], MAX_TOK_PER_SPLIT
    )
    Q_l_te = apply_in_norm(layer, H_l_te)
    Qn_l_te = apply_slot_qn(layer, Q_l_te).double()

    Cue_l_te = torch.cat([x for ep in EP_CUES[ln][SPLIT:] for x in ep], dim=0)
    Cuen_l_te = apply_slot_qn(layer, Cue_l_te).double()

    raw_sk = layer.slot_keys.detach().float().cpu().reshape(-1, 1024)  # (2048, 1024) before normalize
    raw_norms = raw_sk.norm(dim=-1)  # init was randn * 1024^-0.5 -> norm ~ 1.0 +/- 0.022
    SK = layer._slot_kn().detach().float().cpu().reshape(-1, 1024).double()  # (2048, 1024) unit norm
    R = F.normalize(torch.randn(2048, 1024, generator=g, dtype=torch.float64), dim=-1)

    cent_q = F.normalize(Qn_l_te.mean(0), dim=-1)
    cos_cent_sk = SK @ cent_q
    cos_cent_r = R @ cent_q

    probe_q = Qn_l_te
    sims_sk_q = probe_q @ SK.T  # (Nq, 2048)
    sims_r_q = probe_q @ R.T
    sims_sk_cue = Cuen_l_te @ SK.T  # (Ncue, 2048)
    sims_r_cue = Cuen_l_te @ R.T

    # Exact two-stage routing used by _consolidate_own (router top-1 -> 256 slots inside that expert)
    with torch.no_grad():
        r_lg_q = layer.router(Q_l_te.to(dev).float()).cpu()
        r_lg_cue = layer.router(Cue_l_te.to(dev).float()).cpu()
    exp_q = r_lg_q.argmax(dim=-1)
    exp_cue = r_lg_cue.argmax(dim=-1)
    hist_q = torch.bincount(exp_q, minlength=8).float()
    hist_cue = torch.bincount(exp_cue, minlength=8).float()

    SK_e = SK.reshape(8, 256, 1024)
    sims_2stage_cue = torch.einsum("nd,esd->nes", Cuen_l_te, SK_e)
    slot_in_exp_cue = sims_2stage_cue[torch.arange(Cuen_l_te.shape[0]), exp_cue].argmax(dim=-1)
    flat_2stage_cue = exp_cue * 256 + slot_in_exp_cue

    # How many slot_keys moved noticeably in parameter norm away from 1.0 (init std of norm is ~1/sqrt(2*1024)=0.0221)
    moved_gt_3sigma = int(((raw_norms - 1.0).abs() > 0.07).sum().item())

    out = {
        "n_holdout_queries": int(probe_q.shape[0]),
        "n_holdout_cues": int(Cuen_l_te.shape[0]),
        "raw_param_norm_mean": round(float(raw_norms.mean()), 4),
        "raw_param_norm_std": round(float(raw_norms.std()), 4),
        "raw_param_norm_min": round(float(raw_norms.min()), 4),
        "raw_param_norm_max": round(float(raw_norms.max()), 4),
        "slots_norm_moved_gt_0p07_from_1": moved_gt_3sigma,
        "sk_pair_cos": pair_cos(SK),
        "rand_pair_cos": pair_cos(R),
        "sk_spectrum": gram_spectrum(SK),
        "rand_spectrum": gram_spectrum(R),
        "cos_to_query_centroid_mean": round(float(cos_cent_sk.mean()), 4),
        "cos_to_query_centroid_std": round(float(cos_cent_sk.std()), 4),
        "cos_to_query_centroid_max": round(float(cos_cent_sk.max()), 4),
        "rand_cos_to_query_centroid_mean": round(float(cos_cent_r.mean()), 4),
        "rand_cos_to_query_centroid_max": round(float(cos_cent_r.max()), 4),
        "flat_top1_unique_slots_on_queries": int(sims_sk_q.argmax(-1).unique().numel()),
        "rand_flat_top1_unique_slots_on_queries": int(sims_r_q.argmax(-1).unique().numel()),
        "flat_top1_unique_slots_on_cues": int(sims_sk_cue.argmax(-1).unique().numel()),
        "rand_flat_top1_unique_slots_on_cues": int(sims_r_cue.argmax(-1).unique().numel()),
        "twostage_unique_slots_on_cues": int(flat_2stage_cue.unique().numel()),
        "query_top1_cos_mean": round(float(sims_sk_q.max(-1).values.mean()), 4),
        "rand_query_top1_cos_mean": round(float(sims_r_q.max(-1).values.mean()), 4),
        "frac_slots_max_cos_gt_03_on_queries": round(float((sims_sk_q.max(0).values > 0.3).float().mean()), 4),
        "rand_frac_slots_max_cos_gt_03_on_queries": round(float((sims_r_q.max(0).values > 0.3).float().mean()), 4),
        "router_expert_hist_queries": [round(float(x / hist_q.sum()), 4) for x in hist_q],
        "router_expert_hist_cues": [round(float(x / hist_cue.sum()), 4) for x in hist_cue],
    }
    print(f"[geom] {ln} slot_keys: moved_norms={moved_gt_3sigma}/2048 "
          f"sk_pr={out['sk_spectrum']['gram_pr']} (rand={out['rand_spectrum']['gram_pr']}) "
          f"flat_top1_q={out['flat_top1_unique_slots_on_queries']}/2048 "
          f"(rand={out['rand_flat_top1_unique_slots_on_queries']}) "
          f"2stage_cues={out['twostage_unique_slots_on_cues']}/2048 "
          f"router_cues={out['router_expert_hist_cues']}", flush=True)
    return out


layer_audits = {
    ln: audit_layer_slots(ln, ly, H_l_te_override=(H_te if ln == "L18" else None))
    for ln, ly in LAYERS.items()
}


# ---------------------------------------------------------------- 5. Premise 2b: Pure-PyTorch Spherical K-Means (fit 0..2 -> holdout 3..5)
def spherical_kmeans(Xn_fit, k, n_iter=35, seed=0):
    """Spherical K-means on unit-norm tensors (N, D). Returns unit-norm centroids (k, D)."""
    gen = torch.Generator().manual_seed(seed)
    N, D = Xn_fit.shape
    Xf = Xn_fit.float()
    if N >= k:
        init_idx = torch.randperm(N, generator=gen)[:k]
        C = F.normalize(Xf[init_idx].clone(), dim=-1)
    else:
        pad = F.normalize(torch.randn(k - N, D, generator=gen), dim=-1)
        C = F.normalize(torch.cat([Xf, pad], dim=0), dim=-1)

    for _ in range(n_iter):
        # Chunked exact cosine assignment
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
            if N == 0:
                sums[empty] = C[empty]
            elif empty.numel() <= N:
                worst = torch.argsort(max_sim)[:empty.numel()]
                sums[empty] = Xf[worst]
            else:
                rep = torch.randint(N, (empty.numel(),), generator=gen)
                sums[empty] = F.normalize(Xf[rep] + 0.05 * torch.randn(empty.numel(), D, generator=gen), dim=-1)
            counts[empty] = 1

        C = F.normalize(sums, dim=-1)
    return C


def eval_centroids(C, Xn_hold_q, Xn_hold_cue):
    k = C.shape[0]
    Cq = C.float()

    def _stats(Xh):
        Xf = Xh.float()
        idx_list, ms_list = [], []
        for i in range(0, Xf.shape[0], 2048):
            sims = Xf[i:i + 2048] @ Cq.T
            ms, idx = sims.max(dim=-1)
            idx_list.append(idx)
            ms_list.append(ms)
        assign = torch.cat(idx_list, dim=0)
        ms_all = torch.cat(ms_list, dim=0)
        counts = torch.bincount(assign, minlength=k).float()
        sh = counts / counts.sum().clamp(min=1.0)
        nz = sh[sh > 0]
        ent = float(-(nz * nz.log()).sum() / math.log(k)) if k > 1 else 1.0
        unif_exp = round(k * (1.0 - ((k - 1.0) / k) ** int(Xf.shape[0])), 1) if k > 1 else 1.0
        return {
            "n_eval": int(Xf.shape[0]),
            "uniform_expected_used": unif_exp,
            "used": int((counts > 0).sum().item()),
            "used_frac": round(float((counts > 0).float().mean().item()), 4),
            "empty": int((counts == 0).sum().item()),
            "max_share": round(float(sh.max().item()), 4),
            "min_share": round(float(sh.min().item()), 4),
            "norm_entropy": round(ent, 4),
            "top1_cos_mean": round(float(ms_all.mean().item()), 4),
        }

    return {"k": k, "on_holdout_queries": _stats(Xn_hold_q), "on_holdout_cues": _stats(Xn_hold_cue)}


def eval_hierarchical_8x256(Xn_fit, Xn_hold_q, Xn_hold_cue, seed=0):
    """Exact 2-stage architecture match: 8 router centroids -> 256 slot centroids inside each expert."""
    C_router = spherical_kmeans(Xn_fit, 8, n_iter=35, seed=seed)
    assign_tr = (Xn_fit.float() @ C_router.T).argmax(dim=-1)
    C_slots = torch.zeros(8, 256, Xn_fit.shape[1], dtype=torch.float32)
    for e in range(8):
        sub = Xn_fit[assign_tr == e]
        C_slots[e] = spherical_kmeans(sub, 256, n_iter=30, seed=seed + 10 + e)

    def _stats_2stage(Xh):
        Xf = Xh.float()
        exp_idx = (Xf @ C_router.T).argmax(dim=-1)
        slot_idx = torch.empty_like(exp_idx)
        top1_cos = torch.empty(Xf.shape[0], dtype=torch.float32)
        for e in range(8):
            m = exp_idx == e
            if m.any():
                sims = Xf[m] @ C_slots[e].T
                ms, si = sims.max(dim=-1)
                slot_idx[m] = si
                top1_cos[m] = ms
        flat = exp_idx * 256 + slot_idx
        exp_counts = torch.bincount(exp_idx, minlength=8).float()
        exp_sh = exp_counts / exp_counts.sum().clamp(min=1.0)
        slot_counts = torch.bincount(flat, minlength=2048).float()
        sh = slot_counts / slot_counts.sum().clamp(min=1.0)
        nz = sh[sh > 0]
        ent = float(-(nz * nz.log()).sum() / math.log(2048))
        unif_exp = round(2048 * (1.0 - (2047.0 / 2048.0) ** int(Xf.shape[0])), 1)
        return {
            "n_eval": int(Xf.shape[0]),
            "uniform_expected_used": unif_exp,
            "router_hist": [round(float(x), 4) for x in exp_sh],
            "router_used": int((exp_counts > 0).sum().item()),
            "slots_used": int((slot_counts > 0).sum().item()),
            "slots_used_frac": round(float((slot_counts > 0).float().mean().item()), 4),
            "max_slot_share": round(float(sh.max().item()), 4),
            "norm_entropy": round(ent, 4),
            "top1_cos_mean": round(float(top1_cos.mean().item()), 4),
        }

    return {"on_holdout_queries": _stats_2stage(Xn_hold_q), "on_holdout_cues": _stats_2stage(Xn_hold_cue)}


# Prepare the 3 candidate representations on L18 slot-address space (fit on eps 0..2, evaluate on eps 3..5)
mu_q_fit = Q_tr.double().mean(0)
Qcn_tr = F.normalize(Q_tr.double() - mu_q_fit, dim=-1).float()
Qcn_te = F.normalize(Q_te.double() - mu_q_fit, dim=-1).float()
Cuecn_tr = F.normalize(Cue_tr.double() - mu_q_fit, dim=-1).float()
Cuecn_te = F.normalize(Cue_te.double() - mu_q_fit, dim=-1).float()

mu_zca, W_zca, zca_meta = fit_zca(Q_tr, shrink=1e-2)
Qzn_tr = F.normalize((Q_tr.double() - mu_zca) @ W_zca.T, dim=-1).float()
Qzn_te = F.normalize((Q_te.double() - mu_zca) @ W_zca.T, dim=-1).float()
Cuezn_tr = F.normalize((Cue_tr.double() - mu_zca) @ W_zca.T, dim=-1).float()
Cuezn_te = F.normalize((Cue_te.double() - mu_zca) @ W_zca.T, dim=-1).float()

# Also test fitting K-means directly on buffered cues vs all tokens (cues are what consolidate() actually writes!)
kmeans_results = {}
for space_name, (Xtr_tok, Xte_tok, Xtr_cue, Xte_cue) in [
    ("raw", (Qn_tr.float(), Qn_te.float(), Cuen_tr.float(), Cuen_te.float())),
    ("centered", (Qcn_tr, Qcn_te, Cuecn_tr, Cuecn_te)),
    ("zca_lam_0.01", (Qzn_tr, Qzn_te, Cuezn_tr, Cuezn_te)),
]:
    t_km = time.time()
    C8 = spherical_kmeans(Xtr_tok, 8, n_iter=35, seed=0)
    C2048 = spherical_kmeans(Xtr_tok, 2048, n_iter=35, seed=1)
    h8x256_tok = eval_hierarchical_8x256(Xtr_tok, Xte_tok, Xte_cue, seed=2)
    kmeans_results[space_name] = {
        "k8_router": eval_centroids(C8, Xte_tok, Xte_cue),
        "k2048_flat": eval_centroids(C2048, Xte_tok, Xte_cue),
        "hier_8x256_fit_tokens": h8x256_tok,
    }
    r8 = kmeans_results[space_name]["k8_router"]
    r2k = kmeans_results[space_name]["k2048_flat"]
    rh = kmeans_results[space_name]["hier_8x256_fit_tokens"]
    print(f"[geom] kmeans[{space_name:12s}] ({time.time()-t_km:.1f}s): "
          f"k8_used={r8['on_holdout_queries']['used']}/8 (max={r8['on_holdout_queries']['max_share']:.3f}, "
          f"ent={r8['on_holdout_queries']['norm_entropy']:.3f}) | "
          f"flat2048_q={r2k['on_holdout_queries']['used']}/2048 "
          f"flat2048_cues={r2k['on_holdout_cues']['used']}/2048 | "
          f"2stage_q={rh['on_holdout_queries']['slots_used']}/2048 "
          f"2stage_cues={rh['on_holdout_cues']['slots_used']}/2048", flush=True)

# Summary comparison table
print("\n[geom] === SUMMARY: L18 SLOT UTILIZATION ON HELD-OUT EPISODES (3..5) ===", flush=True)
l18a = layer_audits["L18"]
print(f"[geom] v30g trained (flat)     : queries={l18a['flat_top1_unique_slots_on_queries']:4d}/2048  "
      f"cues={l18a['flat_top1_unique_slots_on_cues']:4d}/2048", flush=True)
print(f"[geom] v30g trained (2-stage)  : cues   ={l18a['twostage_unique_slots_on_cues']:4d}/2048  "
      f"(router max_share={max(l18a['router_expert_hist_cues']):.3f})", flush=True)
print(f"[geom] fresh randn (flat)      : queries={l18a['rand_flat_top1_unique_slots_on_queries']:4d}/2048  "
      f"cues={l18a['rand_flat_top1_unique_slots_on_cues']:4d}/2048", flush=True)
for sp in ("raw", "centered", "zca_lam_0.01"):
    r2k = kmeans_results[sp]["k2048_flat"]
    rh = kmeans_results[sp]["hier_8x256_fit_tokens"]
    print(f"[geom] kmeans {sp:13s} flat: queries={r2k['on_holdout_queries']['used']:4d}/2048  "
          f"cues={r2k['on_holdout_cues']['used']:4d}/2048 | "
          f"2-stage queries={rh['on_holdout_queries']['slots_used']:4d}/2048  "
          f"cues={rh['on_holdout_cues']['slots_used']:4d}/2048", flush=True)

out_payload = {
    "ckpt": ckpt,
    "variant": variant,
    "env": V30G_ENV,
    "data": DATA,
    "data_lines": N_LINES,
    "data_md5": MD5,
    "split_note": f"episode-disjoint K={GEOM_K}: fit episodes 0..{SPLIT-1}, held-out episodes {SPLIT}..{N_EPS-1}",
    "code_facts": code_facts,
    "premise1_spaces": premise1_spaces,
    "premise1_rls_keys": key_spectra,
    "premise2_layer_audits": layer_audits,
    "premise2_spherical_kmeans_L18": kmeans_results,
}

out_path = os.path.join(outdir, "geometry_results.json")
with open(out_path, "w") as fh:
    json.dump(out_payload, fh, indent=2, ensure_ascii=False)
    fh.flush()
    os.fsync(fh.fileno())
print(f"[geom] wrote {out_path}", flush=True)

sys.stdout.flush()
sys.stderr.flush()
if os.environ.get("GEOM_HARD_EXIT", "1") == "1":
    os._exit(0)
