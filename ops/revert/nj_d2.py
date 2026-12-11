"""Neighbor-joining on squared weight distances (D^2) for root finding. POST HOC (2026-12-11).

Under orthogonal increments, squared distance is additive along tree paths (Pythagoras), so D^2, not D,
is the natural tree metric. Rules fixed before looking at results:
  A  pendant: root = release with the shortest pendant edge (it sits on an internal node).
  B  center:  root = release with the smallest tree-path distance to the node minimizing the
              summed path length to all releases (tree median).
Diagnostic: four-point-condition violation of D vs D^2 (lower = more tree-like).
Input: out/mother_*.json and out/heldout_*.json (D_frob, base last). Reads no weights.
"""
import itertools
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = [("mother_q25h12", "Qwen2.5-0.5B heavy-12"), ("mother_q25h19", "Qwen2.5-0.5B heavy-19"),
        ("mother_q3_06b", "Qwen3-0.6B official"), ("mother_q3_4b", "Qwen3-4B official"),
        ("mother_moonlight", "Moonlight-16B official"),
        ("heldout_llama32_1b", "Llama-3.2-1B (held-out)"), ("heldout_smollm2_360m", "SmolLM2-360M (held-out)"),
        ("heldout_gemma3_1b", "gemma-3-1b (held-out)"), ("heldout_qwen25_1p5b", "Qwen2.5-1.5B (held-out)")]


def nj(M, n):
    """Neighbor joining on dissimilarity M (list of lists) over leaves 0..n-1. Returns adjacency {u: {v: len}}."""
    act = list(range(n))
    d = {(i, j): M[i][j] for i in range(n) for j in range(n)}
    adj = {i: {} for i in range(n)}
    nxt = n
    while len(act) > 2:
        r = len(act)
        S = {i: sum(d[i, k] for k in act if k != i) for i in act}
        best = None
        for a, b in itertools.combinations(act, 2):
            q = (r - 2) * d[a, b] - S[a] - S[b]
            if best is None or q < best[0]:
                best = (q, a, b)
        _, a, b = best
        la = 0.5 * d[a, b] + (S[a] - S[b]) / (2 * (r - 2))
        lb = d[a, b] - la
        u = nxt
        nxt += 1
        adj[u] = {}
        for x, l in ((a, la), (b, lb)):
            adj[u][x] = l
            adj[x][u] = l
        for k in act:
            if k not in (a, b):
                d[u, k] = d[k, u] = 0.5 * (d[a, k] + d[b, k] - d[a, b])
        d[u, u] = 0.0
        act = [k for k in act if k not in (a, b)] + [u]
    a, b = act
    adj[a][b] = adj[b][a] = d[a, b]
    return adj


def paths(adj, s):
    out, st = {s: 0.0}, [s]
    while st:
        u = st.pop()
        for v, l in adj[u].items():
            if v not in out:
                out[v] = out[u] + max(l, 0.0)
                st.append(v)
    return out


def fourpoint(M, idx, rng, cap=3000):
    """Mean relative violation: (largest - second largest of the three pair sums) / largest. 0 = perfect tree."""
    qs = list(itertools.combinations(idx, 4))
    rng.shuffle(qs)
    tot = 0.0
    for i, j, k, l in qs[:cap]:
        s = sorted([M[i][j] + M[k][l], M[i][k] + M[j][l], M[i][l] + M[j][k]])
        tot += (s[2] - s[1]) / max(s[2], 1e-30)
    return tot / max(1, min(cap, len(qs)))


def roots(D, idx):
    M2 = [[D[i][j] ** 2 for j in idx] for i in idx]
    n = len(idx)
    adj = nj(M2, n)
    pend = {i: max(next(iter(adj[i].values())), 0.0) for i in range(n)}
    A = min(range(n), key=lambda i: pend[i])
    P = {u: paths(adj, u) for u in adj}
    center = min(adj, key=lambda u: sum(P[u][i] for i in range(n)))
    B = min(range(n), key=lambda i: P[center][i])
    return idx[A], idx[B]


def main():
    rng = random.Random(0)
    L = ["# Neighbor-joining on D^2 (post hoc)", "",
         "| release set | best release | NJ-D² pendant (A) | NJ-D² center (B) | base chosen when included: A / B | 4-pt violation D | 4-pt violation D² |",
         "|---|---:|---:|---:|---|---:|---:|"]
    res = {}
    for stem, label in SETS:
        r = json.load(open(os.path.join(HERE, "out", stem + ".json")))
        D, names = r["D_frob"], r["names"]
        N = len(names)
        orel = [r["oracle_rel"][x] for x in names]
        hid = list(range(N - 1))
        best = min(hid, key=lambda i: orel[i])
        a_h, b_h = roots(D, hid)
        a_i, b_i = roots(D, list(range(N)))
        fD = fourpoint(D, hid, rng)
        fD2 = fourpoint([[x * x for x in row] for row in D], hid, rng)
        res[label] = {"best": names[best], "A_hidden": names[a_h], "B_hidden": names[b_h],
                      "A_incl": names[a_i], "B_incl": names[b_i], "fourpoint_D": fD, "fourpoint_D2": fD2,
                      "orel": {names[i]: orel[i] for i in range(N)}}
        L.append(f"| {label} ({N-1}) | {100*orel[best]:.2f}% | {100*orel[a_h]:.2f}% | {100*orel[b_h]:.2f}% | "
                 f"{'yes' if a_i == N-1 else 'no'} / {'yes' if b_i == N-1 else 'no'} | {fD:.3f} | {fD2:.3f} |")
        print(L[-1], "| A:", names[a_h].split('/')[-1], "B:", names[b_h].split('/')[-1], flush=True)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "out", "nj_d2.json"), "w"), indent=1)
    open(os.path.join(HERE, "out", "nj_d2.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
