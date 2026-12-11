"""Per-tensor candidate selection by an orthogonality score (base-free); scoring from Grams."""
import sys, json, math
import numpy as np
sys.argv = sys.argv[:2] if len(sys.argv) > 1 else ["x", "out/grams_heavy12.json"]
exec(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath("apex_lab.py")), "apex_lab.py")).read().split("rows = []")[0])


def U(Gc, w):  # Gram of u_i = θ_i − c, c = Σ w θ
    Gw = Gc @ w
    return Gc - Gw[:, None] - Gw[None, :] + w @ Gc @ w


def orth_score(Gc, w):
    Uu = U(Gc, w)
    n = np.maximum(np.diag(Uu), 0)
    iu = np.triu_indices(K, 1)
    den = (n[iu[0]] * n[iu[1]]).sum()
    return float((Uu[iu] ** 2).sum() / max(den, 1e-300))


def apex_pw(Gm, alpha):
    Gc = centered(Gm)
    D = np.diag(Gc)[:, None] + np.diag(Gc)[None] - 2 * Gc
    iu = np.triu_indices(K, 1)
    Dp = np.maximum(D[iu], 0) + 1e-12 * max(D[iu].mean(), 1e-300)
    pw = (Dp / Dp.mean()) ** (alpha / 2)
    return apex(Gm, pair_w=pw)


def cands(k):
    Gm = G[k]
    C = {"apex": apex(Gm)}
    for a in (0.5,):
        C[f"apex_pw{a}"] = apex_pw(Gm, a)
    for i in range(K):
        e = np.zeros(K); e[i] = 1
        C[f"child{i}"] = e
    return C


res = {}
pick_counts = {}
for rule in ("apex", "best_apex_by_orth", "best_any_by_orth", "ORACLE_best_cand"):
    W = {}
    for k in keys:
        C = cands(k)
        Gc = centered(G[k])
        if rule in C:
            W[k] = C[rule]
        elif rule == "best_apex_by_orth":
            W[k] = min((v for n, v in C.items() if n.startswith("apex")), key=lambda w: orth_score(Gc, w))
        elif rule == "best_any_by_orth":
            n = min(C, key=lambda n: orth_score(Gc, C[n]))
            pick_counts[n.rstrip("0123456789") if n.startswith("child") else n] = pick_counts.get(n.rstrip("0123456789") if n.startswith("child") else n, 0) + 1
            W[k] = C[n]
        else:
            W[k] = min(C.values(), key=lambda w: err2(k, w))
    res[rule] = rel(W)
    print(f"{rule:25s} {100*res[rule]:.3f}%")
print("picks:", pick_counts)
