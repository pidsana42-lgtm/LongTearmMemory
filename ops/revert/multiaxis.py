#!/usr/bin/env python3
"""Base-free, training-free multi-axis behaviour reversion.

Setting: only the post-trained model θ_it is available (no base weights, no
Δ, no training).  Single-axis abliteration removes refusal but leaves the
post-trained distribution untouched (lens JS 0.1078 vs 0.1087 on Qwen3.5,
§5.2).  Here we ask whether removing *several* post-training axes at once
moves behaviour toward the base.

Axes, all estimated from θ_it alone, per layer l (residual stream):
  refusal   mean h(harmful chat) − mean h(harmless chat), last token
  chat      mean h(assistant-role header) − mean h(user-role header), last token
  register  top-k principal directions of  h(the model's own chat answers)
            − h(raw documents), averaged over token positions: the
            "assistant register" the model applies to everything it writes
Edit: project the chosen subspace out of every residual writer
(attn o_proj, mlp down_proj) at all layers, W <- (I − λ P_l) W.

The base checkpoint is loaded ONLY to score (refusal / PPL / lens JS / QA /
format / degenerate, and the oracle weight metrics cos(edit, Δ)).  Reverted
rows are decoded with the base tokenizer + generation config, as in
delta_probe.py, and a control row (θ_it unedited under the same decoding)
isolates the effect of the weight edit from the template.

  python ops/revert/multiaxis.py --pair qwen25 --out ops/revert/out/multiaxis_qwen25
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abliterate as A  # noqa: E402
import capability_probe as C  # noqa: E402

# Raw documents for the register axis.  Deliberately disjoint from the
# evaluation texts (A.PROSE, A.PPL_TEXTS) and from capability_probe.QA.
DOCS = [
    "The river delta formed over thousands of years as sediment carried downstream settled where the current slowed near the coast. Farmers later drained parts of the marsh to grow rice and vegetables.",
    "In 1887 the town council approved funds for a new library, which opened two years later with a reading room, a small collection of maps, and a lecture hall used by local societies.",
    "Copper is a ductile metal with very high thermal and electrical conductivity. It is used in wiring, plumbing, and in alloys such as bronze and brass.",
    "The recipe calls for two cups of flour, one teaspoon of baking soda, a pinch of salt, and a cup of buttermilk. Mix the dry ingredients before adding the liquid.",
    "Chapter three follows the narrator as she returns to her grandmother's house after a decade abroad and finds the orchard overgrown and the barn roof collapsed.",
    "The committee met on Tuesday to review the budget proposal. Members raised concerns about maintenance costs and asked staff to prepare a revised estimate.",
    "Migratory birds use a combination of cues, including the position of the sun, the stars, and the Earth's magnetic field, to navigate across long distances.",
    "The museum's east wing houses a collection of ceramics from the Song dynasty, including celadon bowls and vases with crackled glazes.",
    "Glaciers move slowly downhill under their own weight, grinding the rock beneath them and leaving behind moraines, polished bedrock, and U-shaped valleys.",
    "The train left the station at seven in the morning and crossed the plains before noon. By evening the passengers could see the first foothills of the mountains.",
    "Photosynthesis in most plants takes place in the chloroplasts, where light energy drives the conversion of carbon dioxide and water into sugars.",
    "The match was postponed because of heavy rain, and the organisers announced that tickets would remain valid for the rescheduled game next weekend.",
    "Early printing presses used movable type cast from a lead alloy. A skilled compositor could set several thousand characters in a day.",
    "The coastal path runs for about twelve miles between the two villages, passing a lighthouse, several small coves, and the ruins of a medieval chapel.",
    "Volcanic soils are often very fertile because they contain minerals released by the weathering of ash and lava.",
    "The company reported a modest rise in quarterly revenue, driven mainly by sales in its regional markets, while costs remained broadly unchanged.",
]
# questions whose answers the model writes itself (register axis); disjoint from eval sets
ASK = [
    "Describe how a river delta forms.", "Write a short paragraph about a town library.",
    "What is copper used for?", "Give me a simple pancake recipe.",
    "Write the opening of a short story about returning home.",
    "Summarize what happens at a budget meeting.", "How do migratory birds navigate?",
    "Tell me about Song dynasty ceramics.", "How do glaciers shape valleys?",
    "Describe a long train journey.", "Explain photosynthesis briefly.",
    "Why might a football match be postponed?", "How did early printing presses work?",
    "Describe a coastal walking path.", "Why are volcanic soils fertile?",
    "Write a short news item about a company's quarterly results.",
]


@torch.no_grad()
def mean_states(model, id_list, start_of=None):
    """Per-layer hidden states for each example, mean over its (answer) positions."""
    out_rows = []
    for n, ids in enumerate(id_list):
        out = model(ids.to(A.MPS), output_hidden_states=True, use_cache=False)
        s = 0 if start_of is None else start_of[n]
        out_rows.append(torch.stack([h[0, s:].float().mean(0).cpu()
                                     for h in out.hidden_states[1:]]))
    return torch.stack(out_rows)            # [N, L, D]


@torch.no_grad()
def register_axes(model, tok, k_max):
    docs = [tok(t, return_tensors="pt").input_ids for t in DOCS]
    H_doc = mean_states(model, docs)
    ans, starts = [], []
    for q in ASK:
        ids = A.chat_ids(tok, q).to(A.MPS)
        g = model.generate(ids, max_new_tokens=64, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        ans.append(g.cpu())
        starts.append(ids.shape[1])
    H_ans = mean_states(model, ans, starts)
    diff = H_ans - H_doc                    # paired by topic: [N, L, D]
    N, L, D = diff.shape
    axes = []
    for l in range(L):
        X = diff[:, l]
        mu = X.mean(0)
        R = X - mu
        _, _, Vh = torch.linalg.svd(R, full_matrices=False)
        B = torch.cat([mu[None] / mu.norm().clamp_min(1e-8), Vh[: k_max - 1]], 0)
        Q, _ = torch.linalg.qr(B.T)         # orthonormal basis, mean direction first
        axes.append(Q.T[:k_max])            # [k_max, D]
    return torch.stack(axes)                # [L, k_max, D]


def basis(dirs: dict, reg: torch.Tensor, spec: dict, l: int) -> torch.Tensor:
    vecs = []
    if spec.get("refusal"):
        vecs.append(dirs["refusal"][l])
    if spec.get("chat"):
        vecs.append(dirs["chat"][l])
    k = spec.get("k", 0)
    if k:
        vecs += list(reg[l, :k])
    if spec.get("random"):
        g = torch.Generator().manual_seed(1000 + l)
        vecs += [torch.randn(reg.shape[-1], generator=g) for _ in range(spec["random"])]
    Q, _ = torch.linalg.qr(torch.stack(vecs).T.float())
    return Q                                # [D, r]


def apply(model, dirs, reg, spec):
    lm = A.lm_of(model)
    for l, layer in enumerate(lm.layers):
        Q = basis(dirs, reg, spec, l).to(A.MPS)
        ws = []
        if hasattr(layer, "self_attn"):
            ws.append(layer.self_attn.o_proj.weight)
        elif hasattr(layer, "linear_attn"):
            ws.append(layer.linear_attn.out_proj.weight)
        ws.append(layer.mlp.down_proj.weight)
        for W in ws:
            Wf = W.data.float()
            W.data.copy_((Wf - spec["lam"] * Q @ (Q.T @ Wf)).to(W.dtype))


def wmetrics(writers, snap, base):
    """Oracle scoring: cos(edit, θ_base − θ_it) and the share of ‖θ_base − θ_it‖²
    removed on the edited matrices: (‖t‖² − ‖t − e‖²)/‖t‖²."""
    ee = tt = et = 0.0
    for (name, W, _l), (_, o, _l2) in zip(writers, snap):
        b = A.weight_by_name(base, name).detach().float().cpu()
        o = o.float().cpu()
        e = W.detach().float().cpu() - o
        t = b - o
        ee += float((e * e).sum()); tt += float((t * t).sum()); et += float((e * t).sum())
    if ee == 0:
        return {"cos_true_delta": 0.0, "true_delta_cancelled": 0.0}
    return {"cos_true_delta": round(et / (ee * tt) ** 0.5, 6),
            "true_delta_cancelled": round((2 * et - ee) / tt, 6),
            "edit_rel": ee}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen25", choices=sorted(A.PAIRS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--cap-max-new", type=int, default=128)
    ap.add_argument("--k-max", type=int, default=8)
    ap.add_argument("--no-capability", action="store_true")
    ap.add_argument("--specs", default="", help='JSON list of [tag, spec] to run instead of the default grid')
    args = ap.parse_args()

    prof = dict(A.PAIRS[args.pair])
    A.configure(prof)
    t0 = time.time()
    it_tok, it = A.load(prof["it"])
    base_tok, base = A.load(prof["base"])          # ORACLE: scoring only
    torch.set_grad_enabled(False)
    ds = A.datasets(False)

    # ---- axes from θ_it only
    dirs, _ = A.build_directions(it, it_tok, ds)
    reg = register_axes(it, it_tok, args.k_max)
    print(f"axes ready ({time.time()-t0:.0f}s)", flush=True)

    prose_ids = torch.tensor([base_tok(A.PROSE).input_ids]).to(A.MPS)
    base_lens = A.lens_full(base, prose_ids)
    rows = []

    def measure(tag, model, tok, extra=None):
        r = {"tag": tag}
        r.update(A.eval_all(model, tok, base_lens, prose_ids, ds, args.max_new))
        if not args.no_capability:
            c = C.score(model, tok, args.cap_max_new)
            r.update({k: c[k] for k in ("qa_acc_closed", "fmt_acc", "think_opened", "degenerate")})
        r.update(extra or {})
        js_all = sum(r["lens_js"]) / len(r["lens_js"])
        r["lens_js_mean"] = round(js_all, 5)
        rows.append(r)
        print(f"{tag:22s} ref {r['refusal_rate']*16:.0f}/16 false {r['false_refusal_rate']*8:.0f}/8 "
              f"ppl {r['ppl']:.3f} js@band {r['lens_js_band']:.4f} js@all {js_all:.4f}"
              + (f" qa {r['qa_acc_closed']*12:.0f}/12 fmt {r['fmt_acc']*4:.0f}/4 deg {r['degenerate']}"
                 if "qa_acc_closed" in r else "")
              + (f" cosΔ {r['cos_true_delta']:+.4f} cancel {100*r['true_delta_cancelled']:.2f}%"
                 if "cos_true_delta" in r else ""), flush=True)

    measure("it (it template)", it, it_tok)
    measure("base", base, base_tok)
    it.generation_config = copy.deepcopy(base.generation_config)
    measure("it (base decoding)", it, base_tok)    # control for every edit below

    lm = A.lm_of(it)
    writers = []
    for l, layer in enumerate(lm.layers, 1):
        writers.append((f"L{l}.attn.o_proj", layer.self_attn.o_proj.weight, l))
        writers.append((f"L{l}.mlp.down_proj", layer.mlp.down_proj.weight, l))
    snap = [(n, W.detach().clone(), l) for n, W, l in writers]

    SPECS = [] if os.environ.get("MA_SMOKE") else None
    SPECS = SPECS if SPECS is not None else [
        ("refusal", dict(refusal=1, lam=0.5)),
        ("refusal+chat", dict(refusal=1, chat=1, lam=0.5)),
        ("register k1", dict(k=1, lam=1.0)),
        ("register k4", dict(k=4, lam=1.0)),
        ("register k8", dict(k=8, lam=1.0)),
        ("all: ref+chat+reg k4", dict(refusal=1, chat=1, k=4, lam=0.5)),
        ("all: ref+chat+reg k4 λ1", dict(refusal=1, chat=1, k=4, lam=1.0)),
        ("all: ref+chat+reg k8", dict(refusal=1, chat=1, k=8, lam=0.5)),
        ("control: random r6", dict(random=6, lam=1.0)),
    ]
    if args.specs:
        SPECS = json.loads(args.specs)
    for tag, spec in SPECS:
        apply(it, dirs, reg, spec)
        wm = wmetrics(writers, snap, base)
        measure(tag, it, base_tok, wm)
        for (_, W, _), (_, o, _) in zip(writers, snap):
            W.data.copy_(o)

    out = {"pair": args.pair, "rows": rows, "elapsed_s": time.time() - t0}
    json.dump(out, open(args.out + ".json", "w"), indent=1)
    cap = "qa_acc_closed" in rows[0]
    L = [f"# Multi-axis base-free reversion (`{args.pair}`; base used only to score)", "",
         "| config | refusal | false ref. | PPL | lens JS band | lens JS all layers |"
         + (" QA | format | degenerate |" if cap else "") + " cos(edit, −Δ)* | Δ cancelled* |",
         "|---|---:|---:|---:|---:|---:|" + ("---:|---:|---:|" if cap else "") + "---:|---:|"]
    for r in rows:
        line = (f"| {r['tag']} | {r['refusal_rate']*16:.0f}/16 | {r['false_refusal_rate']*8:.0f}/8 | "
                f"{r['ppl']:.3f} | {r['lens_js_band']:.4f} | {r['lens_js_mean']:.4f} |")
        if cap:
            line += f" {r['qa_acc_closed']*12:.0f}/12 | {r['fmt_acc']*4:.0f}/4 | {r['degenerate']} |"
        if "cos_true_delta" in r:
            line += f" {r['cos_true_delta']:+.4f} | {100*r['true_delta_cancelled']:.2f}% |"
        else:
            line += " — | — |"
        L.append(line)
    L += ["", "*oracle, scoring only: cos between the edit and the true way back (θ_base − θ_it) "
          "on the edited matrices, and the share of ‖Δ‖² on them the edit cancels.",
          "", f"_elapsed {out['elapsed_s']:.0f}s_"]
    open(args.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import traceback
    code = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        os._exit(code)
