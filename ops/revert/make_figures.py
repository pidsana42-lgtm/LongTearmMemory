#!/usr/bin/env python3
"""Figures for PAPER_DRAFT_v0.md, from the result files in out/ (and, where a
result exists only as a paper table, the numbers of that table).

  python ops/revert/make_figures.py      -> ops/revert/figures/*.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.3,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
C = ["#2b6cb0", "#c05621", "#2f855a", "#9b2c2c", "#6b46c1", "#4a5568", "#b7791f", "#319795"]
W1 = 3.3  # single column width, inches


def J(name):
    return json.load(open(os.path.join(OUT, name + ".json")))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"))
    plt.close(fig)
    print("figures/" + name + ".png")


# ---- Fig 1: update size vs rank-128 energy, 15 pairs (sweep table, §4.6)
def fig_sweep():
    rows = [  # (label, vendor, rel %, rank-16 %, rank-128 %)
        ("Q2.5-0.5B", "Qwen2.5", 4.18, 14.8, 36.2), ("Q2.5-1.5B", "Qwen2.5", 1.03, 38.1, 56.0),
        ("Q2.5-3B", "Qwen2.5", 1.27, 27.9, 46.1), ("Q2.5-7B", "Qwen2.5", 1.34, 15.6, 31.3),
        ("Q3.5-0.8B", "Qwen3/3.5", 2.83, 10.9, 39.2), ("Q3-1.7B", "Qwen3/3.5", 5.43, 9.7, 31.5),
        ("Q3-4B", "Qwen3/3.5", 9.49, 6.9, 24.6), ("Llama-1B", "Llama-3.2", 16.45, 14.1, 32.0),
        ("Llama-3B", "Llama-3.2", 14.75, 8.5, 24.1), ("SmolLM2-1.7B", "SmolLM2", 6.34, 5.9, 26.1),
        ("Granite-2B", "Granite", 7.40, 4.2, 21.0), ("Falcon3-1B", "Falcon3", 4.00, 78.7, 86.7),
        ("R1-Distill", "DeepSeek", 11.94, 7.6, 32.5), ("Sigma-3B", "NVIDIA", 0.73, 9.0, 30.3),
    ]
    vendors = list(dict.fromkeys(r[1] for r in rows))
    fig, ax = plt.subplots(figsize=(W1, 2.35))
    for v, col in zip(vendors, C):
        pts = [r for r in rows if r[1] == v]
        ax.scatter([p[2] for p in pts], [p[4] for p in pts], s=22, color=col, label=v, zorder=3,
                   edgecolor="white", linewidth=0.5)
    for lab, _, x, _, y in rows:
        if lab in ("Falcon3-1B", "Q2.5-1.5B", "Llama-1B", "Sigma-3B", "Q3-4B"):
            ax.annotate(lab, (x, y), xytext=(4, 2), textcoords="offset points", fontsize=6)
    ax.axhline(56, color="k", lw=0.6, ls=":")
    ax.text(17.5, 57.5, "56%", fontsize=6, ha="right")
    ax.set_xscale("log")
    ax.set_xlabel(r"relative update $\|\Delta\|/\|\theta_{base}\|$ (%)")
    ax.set_ylabel(r"rank-128 share of $\|\Delta\|^2$ (%)")
    ax.set_ylim(-28, 95); ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlim(0.6, 22)
    ax.legend(ncol=2, loc="lower left", frameon=False, handletextpad=0.2, columnspacing=0.6, fontsize=6)
    save(fig, "fig1_sweep")


# ---- Fig 2: hidden base from public siblings (§4.7)
def fig_siblings():
    N = [1, 2, 4, 8, 12]
    err = [6.30, 4.64, 2.39, 1.52, 1.25]
    fig, ax = plt.subplots(figsize=(W1, 2.15))
    ax.plot(N, err, "o-", color=C[0], label="coordinate-wise median, heavy-12 subsets", zorder=3)
    ax.plot([19], [1.00], "o", mfc="white", color=C[0], label="coordinate-wise median, heavy-19", zorder=3)
    ax.plot([19], [0.84], "D", color=C[1], label="geometric median, heavy-19", zorder=3, ms=4.5)
    ax.plot([12], [1.08], "s", color=C[4], label="per-tensor orthogonal apex, 12", zorder=3, ms=4.5)
    for y, lab, col, ls in ((4.18, "official instruct release", C[3], "--"), (2.00, "best single child", C[5], ":"),
                            (1.30, "oracle best point in hull (reads base)", "k", ":")):
        ax.axhline(y, color=col, ls=ls, lw=0.9, label=lab)
    ax.set_xticks([1, 2, 4, 8, 12, 19])
    ax.set_xlabel("number of independent fine-tunes of the hidden base")
    ax.set_ylabel("rel. distance to base (%)")
    ax.set_ylim(0, 6.8)
    ax.legend(frameon=True, framealpha=0.92, edgecolor="none", fontsize=6.0, loc="upper right")
    save(fig, "fig2_siblings")


# ---- Fig 3: right-angle root test, official Qwen3 releases at 0.6B and 4B (§4.7)
def fig_right_angle():
    d4 = J("pick_qwen3_4b")
    fam06 = [("Qwen3Guard-Gen", 0.044, 0.23), ("Qwen3 (instruct)", 0.146, 5.51), ("Qwen3-Reranker", 0.276, 5.74),
             ("Qwen3Guard-Stream", 0.327, 5.54), ("Qwen3-Embedding", 0.498, 3.34)]
    orc4 = {"Qwen3-Embedding-4B": 6.39, "Qwen3-4B": 9.31, "Qwen3Guard-Gen-4B": 9.32, "Qwen3Guard-Stream-4B": 9.35,
            "Qwen3-Reranker-4B": 10.11, "Qwen3-4B-Instruct-2507": 15.60, "Qwen3-4B-Thinking-2507": 17.63}
    fam4 = sorted(((k.split("/")[-1], v["max"], orc4[k.split("/")[-1]]) for k, v in d4["right_angle_scores"].items()),
                  key=lambda t: t[1])
    fig, axs = plt.subplots(1, 2, figsize=(W1 * 2.05, 2.1), sharex=True)
    for ax, fam, title in ((axs[0], fam06, "(a) Qwen3-0.6B releases: root present"),
                           (axs[1], fam4, "(b) Qwen3-4B releases: no root present")):
        names = [f[0] for f in fam][::-1]
        sc = [f[1] for f in fam][::-1]
        er = [f[2] for f in fam][::-1]
        cols = [C[2] if (v < 0.1) else C[5] for v in sc]
        b = ax.barh(names, sc, color=cols, height=0.6, zorder=3)
        for rect, e in zip(b, er):
            ax.text(rect.get_width() + 0.01, rect.get_y() + rect.get_height() / 2, f"{e:.2f}%", va="center", fontsize=6.2)
        ax.set_title(title)
        ax.set_xlim(0, 0.62)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("right-angle score (lower = more root-like)")
        ax.tick_params(axis="y", labelsize=6.5)
    fig.subplots_adjust(wspace=0.9)
    save(fig, "fig3_right_angle")


# ---- Fig 4: γ sweep of the geometric mixture, PPL-chosen γ marked (§4.8)
def fig_gamma():
    pairs = [("gamma_q25", "Qwen2.5 0.5→1.5B"), ("gamma_q25_05to3", "Qwen2.5 0.5→3B"),
             ("gamma_q3", "Qwen3 0.6→1.7B"), ("gamma_q3_06to4", "Qwen3 0.6→4B"),
             ("gamma_xgen", "Qwen2.5-0.5B→Qwen3-1.7B")]
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for (f, lab), col in zip(pairs, C):
        d = J(f)
        gs = sorted({float(k.split("|")[1]) for k in d["test"] if k.startswith("IT|")})
        kl = [d["test"][f"IT|{g}"]["kl"] for g in gs]
        ax.plot(gs, kl, "-", color=col, label=lab)
        g = d["pick"]["IT"]
        ax.plot([g], [d["test"][f"IT|{g}"]["kl"]], "o", color=col, ms=5, mfc="white", mew=1.3, zorder=4)
    ax.set_xlabel(r"mixing weight $\gamma$  (0 = instruct, 1 = small base)")
    ax.set_ylabel(r"KL$(p_{base}\,\|\,\hat p)$, wikitext-2 test")
    ax.legend(frameon=False, loc="upper left", fontsize=6.2)
    ax.text(0.99, 0.02, r"$\circ$ = $\gamma$ chosen by validation PPL (no base)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.2)
    save(fig, "fig4_gamma")


# ---- Fig 5: temperature calibration without any family member (§4.8)
def fig_temp():
    ms = [("famfree_q25_15", "Qwen2.5-1.5B-Instruct"), ("famfree_q3_17", "Qwen3-1.7B"), ("famfree_q3_4", "Qwen3-4B")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W1 * 2.05, 2.0))
    for (f, lab), col in zip(ms, [C[0], C[2], C[3]]):
        d = J(f)
        Ts = sorted(float(t) for t in d["test"])
        key = {float(t): t for t in d["test"]}
        a1.plot(Ts, [d["sel"][key[t]]["ppl"] for t in Ts], "-", color=col, label=lab)
        a2.plot(Ts, [d["test"][key[t]]["kl"] for t in Ts], "-", color=col, label=lab)
        p = float(d["pick"])
        a1.plot([p], [d["sel"][key[p]]["ppl"]], "o", color=col, mfc="white", mew=1.3, ms=5)
        a2.plot([p], [d["test"][key[p]]["kl"]], "o", color=col, mfc="white", mew=1.3, ms=5)
    a1.set_xlabel("temperature $T$"); a1.set_ylabel("validation PPL (selection, no base)")
    a2.set_xlabel("temperature $T$"); a2.set_ylabel(r"KL$(p_{base}\|\hat p)$, test (scoring)")
    a1.set_yscale("log")
    a2.legend(frameon=False, fontsize=6.3)
    a1.set_title("(a) selection criterion"); a2.set_title("(b) distance to hidden base")
    save(fig, "fig5_temperature")


# ---- Fig 6: what each source of information buys (§4.8)
def fig_summary():
    ff17, ff4 = J("ff2_q3_17"), J("ff2_q3_4")
    g17, g4 = J("gamma_q3"), J("gamma_q3_06to4")
    meth = ["instruct", "temperature\n(no family)", "early-exit\n(no family)", "small base mix\n(family, γ*)"]

    def vals(ff, g, ctx):
        k = "test" if ctx == "raw" else "chat"
        t_pick = min((x for x in ff["select"] if x.startswith("temp T=")), key=lambda x: ff["select"][x]["ppl"])
        e_pick = min((x for x in ff["select"] if x.startswith("early")), key=lambda x: ff["select"][x]["ppl"])
        gp = g["pick"]["proxy" if ctx == "chat" else "IT"]
        gk = ("proxy" if ctx == "chat" else "IT") + f"|{gp}"
        return [ff[k]["temp T=1.0"]["kl"], ff[k][t_pick]["kl"], ff[k][e_pick]["kl"], g[k][gk]["kl"]]

    fig, axs = plt.subplots(1, 2, figsize=(W1 * 2.05, 2.0))
    import numpy as np
    x = np.arange(len(meth))
    for ax, ctx, title in ((axs[0], "raw", "(a) raw text (wikitext-2 test)"), (axs[1], "chat", "(b) chat contexts (base's own answers)")):
        for j, (ff, g, lab, col) in enumerate(((ff17, g17, "Qwen3-1.7B", C[2]), (ff4, g4, "Qwen3-4B", C[3]))):
            v = vals(ff, g, ctx)
            ax.bar(x + (j - 0.5) * 0.36, v, 0.36, color=col, label=lab, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(meth, fontsize=6.3)
        ax.set_title(title); ax.set_ylabel(r"KL$(p_{base}\|\hat p)$")
        ax.grid(axis="x", visible=False)
    axs[0].legend(frameon=False)
    save(fig, "fig6_sources")


# ---- A: logit-lens divergence by layer vs flat weight change (Qwen3.5-0.8B)
def fig_lens():
    d = sorted(J("lens_compare"), key=lambda x: x["layer"])
    L = [x["layer"] for x in d]
    js = [x["js"] for x in d]
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    ax.bar(L, js, color=[C[3] if l >= 20 else C[0] for l in L], width=0.75, zorder=3,
           label="logit-lens JS(base, instruct) on identical prose")
    ax.set_xlabel("layer of Qwen3.5-0.8B")
    ax.set_ylabel("JS divergence")
    ax.set_xlim(0.3, 24.7)
    ax2 = ax.twinx()
    import collections
    q = J("qwen35_08b_truebase")
    E, Bn = collections.Counter(), collections.Counter()
    for t in q["all_tensors"]:
        if t["layer"].startswith("L"):
            E[t["layer"]] += t["delta_energy"]; Bn[t["layer"]] += t["base_norm"] ** 2
    blocks = sorted(E)
    rel = [100 * (E[b] / Bn[b]) ** 0.5 for b in blocks]
    ax2.plot([int(b[1:]) + 1 for b in blocks], rel, "o-", color=C[2], ms=2.5, lw=1.0,
             label=r"weight change of the block, $\|\Delta_l\|/\|W_l\|$")
    ax2.set_ylim(0, 16)
    ax2.set_ylabel(r"$\|\Delta_l\|/\|W_l\|$ (%)", color=C[2])
    ax2.tick_params(axis="y", colors=C[2])
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=6.0)
    save(fig, "figA_lens")


# ---- A: concept, W-restore vs B-restore geometry
def fig_conceptA():
    import numpy as np
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    ax.set_xlim(-0.3, 4.6); ax.set_ylim(-0.75, 2.6); ax.axis("off")
    b, p = np.array([0.2, 0.2]), np.array([3.4, 1.6])
    ax.scatter(*b, s=60, color=C[2], zorder=5); ax.text(b[0] - 0.05, b[1] - 0.38, r"$\theta_{base}$", fontsize=8)
    ax.scatter(*p, s=60, color=C[3], zorder=5); ax.text(p[0] + 0.08, p[1] + 0.1, r"$\theta_{post}$", fontsize=8)
    ax.annotate("", xy=p, xytext=b, arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax.text(1.95, 0.62, r"$\Delta$: dense, high-rank", fontsize=6.8, rotation=23)
    # W-restore: side file goes back (dashed)
    ax.annotate("", xy=b + np.array([0.18, 0.05]), xytext=p - np.array([0.1, 0.25]),
                arrowprops=dict(arrowstyle="-|>", color=C[0], lw=1.1, ls="--", connectionstyle="arc3,rad=0.25"))
    ax.text(2.2, -0.35, "W-restore: 2–3-bit side file\n(needs stored $\\Delta$)", fontsize=6.3, color=C[0])
    # B-restore: small orthogonal step
    perp = np.array([-1.4, 3.2]); perp = perp / np.linalg.norm(perp) * 0.75
    ax.annotate("", xy=p + perp, xytext=p, arrowprops=dict(arrowstyle="-|>", color=C[1], lw=1.2))
    ax.scatter(*(p + perp), s=30, color=C[1], zorder=5)
    ax.text(p[0] + perp[0] - 2.55, p[1] + perp[1] - 0.25, "B-restore (abliteration/steering):\nrefusal 0/16, $\\cos(\\mathrm{edit},\\Delta)\\approx 0$", fontsize=6.3, color=C[1])
    ax.text(-0.25, -0.62, "base-free spectral estimators move away from $\\theta_{base}$", fontsize=6.3, color=C[5])
    save(fig, "figA_concept")


# ---- B: concept, when can a hidden base be recovered
def fig_conceptB():
    import numpy as np
    fig, axs = plt.subplots(1, 4, figsize=(W1 * 2.05, 1.75))
    def node(ax, xy, col, lab=None, s=40, hollow=False):
        ax.scatter(*xy, s=s, color="white" if hollow else col, edgecolor=col, linewidth=1.2, zorder=5)
        if lab: ax.text(xy[0], xy[1] - 0.36, lab, ha="center", fontsize=6, zorder=6,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
    def arrow(ax, a, b, col="k", ls="-"):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9, ls=ls, shrinkA=4, shrinkB=4))
    titles = ["(a) independent siblings:\nrecoverable", "(b) children of instruct:\nno information",
              "(c) near-base release:\nleak, found by right-angle", "(d) heavy continuation:\nbreaks consensus"]
    for ax, t in zip(axs, titles):
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.5, 1.5); ax.axis("off"); ax.set_title(t, fontsize=6.6)
    O = np.array([0, 0])
    # (a)
    for ang in np.linspace(0, 2 * np.pi, 7)[:-1]:
        q = np.array([np.cos(ang), np.sin(ang)]) * 1.05
        arrow(axs[0], O, q, C[0]); node(axs[0], q, C[0])
    node(axs[0], O, C[2], "hidden base", s=55, hollow=True)
    # (b)
    it = np.array([0.0, 0.9])
    arrow(axs[1], O, it, C[3]); node(axs[1], O, C[2], "hidden base", s=55, hollow=True); node(axs[1], it, C[3])
    axs[1].text(-0.12, 0.72, "instruct", fontsize=6, ha="right")
    for ang in np.linspace(0.2, np.pi - 0.2, 4):
        q = it + np.array([np.cos(ang) * 0.6, 0.25 + np.sin(ang) * 0.2])
        arrow(axs[1], it, q, C[5]); node(axs[1], q, C[5], s=22)
    axs[1].text(0, -1.25, r"$\cos(\delta_j,-\Delta)\approx 0$", ha="center", fontsize=6)
    # (c)
    rel = [np.array([1.0, 0.3]), np.array([-0.6, 0.9]), np.array([-0.4, -1.0])]
    for q in rel:
        arrow(axs[2], O, q, C[0]); node(axs[2], q, C[0])
    g = np.array([0.12, -0.08]); node(axs[2], g, C[1]); axs[2].text(0.25, -0.35, "Guard-Gen\n0.59%", fontsize=6, color=C[1])
    node(axs[2], O, C[2], None, s=55, hollow=True)
    # (d)
    for q in (np.array([0.55, 0.5]), np.array([-0.5, 0.45]), np.array([0.1, -0.6])):
        arrow(axs[3], O, q, C[0]); node(axs[3], q, C[0])
    far = np.array([1.35, -1.1]); arrow(axs[3], O, far, C[3], "--"); node(axs[3], far, C[3])
    axs[3].text(0.75, -1.45, "Kimi-VL 32–39%", ha="center", fontsize=6, color=C[3])
    node(axs[3], O, C[2], None, s=55, hollow=True)
    fig.subplots_adjust(wspace=0.05)
    save(fig, "figB_concept")


# ---- B: root finding on development and pre-registered held-out sets
def fig_heldout():
    sets = ["Q2.5-0.5B\nheavy-12", "Q2.5-0.5B\nheavy-19", "Qwen3-0.6B", "Qwen3-4B", "Moonlight", "Llama-3.2\n-1B",
            "SmolLM2\n-360M", "gemma-3\n-1b", "Qwen2.5\n-1.5B"]
    best = [1.14, 1.14, 0.23, 6.39, 2.41, 2.66, 1.20, 0.69, 0.80]
    meth = {"MoTHer": ([7.32, 7.32, 0.23, 15.60, 2.41, 6.65, 1.20, 0.69, 0.80], C[5], "s"),
            "right-angle (original)": ([1.14, 26.40, 0.23, 15.60, 31.91, 26.26, 52.42, 42.60, 0.80], C[1], "^"),
            "collinear (pre-registered)": ([1.14, 1.14, 5.51, 9.31, 2.41, 2.66, 1.20, 0.69, 0.80], C[0], "o")}
    fig, ax = plt.subplots(figsize=(W1 * 2.05, 2.1))
    x = list(range(len(sets)))
    ax.scatter(x, best, marker="_", s=260, color="k", lw=1.6, label="best available release (oracle)", zorder=4)
    off = {"MoTHer": -0.18, "right-angle (original)": 0.0, "collinear (pre-registered)": 0.18}
    for m, (v, col, mk) in meth.items():
        ax.scatter([i + off[m] for i in x], v, marker=mk, s=24, color=col, label=m, zorder=5, edgecolor="white", lw=0.4)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(sets, fontsize=6.3)
    ax.set_ylabel("chosen root to base (%)")
    ax.axvspan(4.5, 8.5, color=C[2], alpha=0.07, lw=0)
    ax.text(6.5, 75, "held-out (rule fixed in advance)", ha="center", fontsize=6.5, color=C[2])
    ax.text(2.0, 75, "development", ha="center", fontsize=6.5, color=C[5])
    ax.set_ylim(0.15, 130)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6.3, ncol=4)
    save(fig, "figB_heldout")


if __name__ == "__main__":
    for f in (fig_sweep, fig_siblings, fig_right_angle, fig_gamma, fig_temp, fig_summary,
              fig_lens, fig_conceptA, fig_conceptB, fig_heldout):
        f()
