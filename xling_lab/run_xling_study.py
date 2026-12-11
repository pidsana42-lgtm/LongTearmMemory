"""
Task 1: Cross-Lingual Personal Fact Alignment Study across Layers 0..23 & v9big Memory Keys (Wk).

Strictly read-only with respect to train_nested.py, Model/, config.py, dataset/, results/.
Writes all outputs to LongTearmMemory/xling_lab/:
  - xling_results.json
  - SUMMARY_TH.md (layer-by-layer tables & v11 recommendation)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
PAIRS_FILE = OUT_DIR / "personal_facts_200.jsonl"
BASE_MODEL_DIR = ROOT / "base_model" / "Qwen3.5-0.8B"
CKPT_BLANK = ROOT / "ckpt_local" / "v9big" / "unified_nested_L18_v9big_blank_mem.pt"
CKPT_LAST = ROOT / "ckpt_local" / "v9big" / "unified_nested_L18_v9big_last_mem.pt"


def load_exact_tokenizer(model_dir: Path):
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    tok_json = model_dir / "tokenizer.json"
    if tok_json.exists():
        from tokenizers import Tokenizer
        raw = Tokenizer.from_file(str(tok_json))
        probe = "1 ปีมีกี่เดือน เมืองหลวงของญี่ปุ่น hello"
        if tok(probe, add_special_tokens=False).input_ids != raw.encode(probe, add_special_tokens=False).ids:
            fast = PreTrainedTokenizerFast(
                tokenizer_file=str(tok_json),
                eos_token=tok.eos_token,
                pad_token=tok.pad_token,
                bos_token=tok.bos_token,
                unk_token=tok.unk_token,
            )
            fast.chat_template = tok.chat_template
            print("[tokenizer] Using exact tokenizer.json PreTrainedTokenizerFast for accurate Thai splits.", flush=True)
            return fast
    return tok


class StandaloneKeyProj(nn.Module):
    """Exact replica of NestedMemoryLayer's in_norm + Wk / Wk2 / Wq / Wq2 key & query projection."""

    def __init__(self, state: dict, prefix: str, d_model: int = 1024, d_mem: int = 512, poly_dim: int = 24):
        super().__init__()
        self.poly_dim = poly_dim
        self.in_norm = nn.RMSNorm(d_model, dtype=torch.float32)
        self.Wk = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.Wq = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.Wk2 = nn.Linear(d_model, poly_dim, bias=False, dtype=torch.float32)
        self.Wq2 = nn.Linear(d_model, poly_dim, bias=False, dtype=torch.float32)

        with torch.no_grad():
            self.in_norm.weight.copy_(state[f"{prefix}.in_norm.weight"].float())
            self.Wk.weight.copy_(state[f"{prefix}.Wk.weight"].float())
            self.Wq.weight.copy_(state[f"{prefix}.Wq.weight"].float())
            self.Wk2.weight.copy_(state[f"{prefix}.Wk2.weight"].float())
            self.Wq2.weight.copy_(state[f"{prefix}.Wq2.weight"].float())

    @torch.no_grad()
    def wk_normed(self, h: torch.Tensor) -> torch.Tensor:
        """Exact linear key branch: Wk(in_norm(h)), unnormalized 512-d."""
        return self.Wk(self.in_norm(h.float()))

    @torch.no_grad()
    def wk_raw(self, h: torch.Tensor) -> torch.Tensor:
        """Raw linear projection Wk(h) without in_norm, 512-d."""
        return self.Wk(h.float())

    @torch.no_grad()
    def feat(self, h: torch.Tensor, query: bool = False) -> torch.Tensor:
        """Exact 1088-d Atlas polynomial feature key/query used inside M."""
        x = self.in_norm(h.float())
        base = (self.Wq if query else self.Wk)(x)
        p = F.normalize((self.Wq2 if query else self.Wk2)(x), dim=-1)
        outer = (p.unsqueeze(-1) * p.unsqueeze(-2)).flatten(-2)
        return F.normalize(torch.cat([F.normalize(base, dim=-1), outer], dim=-1), dim=-1)


def compute_metrics(th_vecs: torch.Tensor, en_vecs: torch.Tensor) -> dict:
    """
    th_vecs, en_vecs: [N, D] raw vectors (NO neutral subtraction!).
    Computes:
      - cos_raw: mean diagonal cosine similarity cos(th_i, en_i)
      - cos_neg: mean off-diagonal cosine similarity cos(th_i, en_j) (i != j)
      - cos_gap: cos_raw - cos_neg
      - r1_th2en: count & fraction where argmax_j cos(th_i, en_j) == i
      - r5_th2en: fraction in top-5
      - r1_en2th: fraction where argmax_i cos(en_j, th_i) == j
      - r1_centered_th2en: R@1 if per-language mean is subtracted (removes shared rogue-dim bias)
    """
    N = th_vecs.shape[0]
    th_n = F.normalize(th_vecs.float(), dim=-1)
    en_n = F.normalize(en_vecs.float(), dim=-1)
    sim = th_n @ en_n.T  # [N, N]

    diag = sim.diag()
    cos_raw = float(diag.mean().item())
    off_sum = float(sim.sum().item() - diag.sum().item())
    cos_neg = off_sum / max(N * (N - 1), 1)

    top1_th2en = sim.argmax(dim=1)
    hits1_th2en = int((top1_th2en == torch.arange(N)).sum().item())
    top5_th2en = sim.topk(min(5, N), dim=1).indices
    hits5_th2en = int((top5_th2en == torch.arange(N)[:, None]).any(dim=1).sum().item())

    top1_en2th = sim.argmax(dim=0)
    hits1_en2th = int((top1_en2th == torch.arange(N)).sum().item())

    # Also measure centered cosine R@1 (diagnostic for anisotropy vs true semantic separation)
    th_c = F.normalize(th_vecs.float() - th_vecs.float().mean(dim=0, keepdim=True), dim=-1)
    en_c = F.normalize(en_vecs.float() - en_vecs.float().mean(dim=0, keepdim=True), dim=-1)
    sim_c = th_c @ en_c.T
    hits1_centered = int((sim_c.argmax(dim=1) == torch.arange(N)).sum().item())

    return {
        "n": N,
        "cos_raw": round(cos_raw, 4),
        "cos_neg": round(cos_neg, 4),
        "cos_gap": round(cos_raw - cos_neg, 4),
        "r1_hits": hits1_th2en,
        "r1": round(hits1_th2en / N, 4),
        "r5": round(hits5_th2en / N, 4),
        "r1_en2th_hits": hits1_en2th,
        "r1_en2th": round(hits1_en2th / N, 4),
        "r1_centered_hits": hits1_centered,
        "r1_centered": round(hits1_centered / N, 4),
    }


def cv_learned_wk_r1(th_vecs: torch.Tensor, en_vecs: torch.Tensor, d_proj: int = 512, folds: int = 5, lam: float = 10.0) -> dict:
    """
    5-fold cross-validated Orthogonal / Ridge alignment ceiling at each layer:
    Simulates training a fresh linear Wk at layer L to align TH and EN representations,
    tested strictly on held-out pairs (retrieve among all 200 EN targets!).
    """
    N, D = th_vecs.shape
    X = F.normalize(th_vecs.float(), dim=-1)
    Y = F.normalize(en_vecs.float(), dim=-1)
    hits = 0
    fold_size = N // folds
    for f in range(folds):
        lo, hi = f * fold_size, (N if f == folds - 1 else (f + 1) * fold_size)
        train_mask = torch.ones(N, dtype=torch.bool)
        train_mask[lo:hi] = False
        Xt, Yt = X[train_mask], Y[train_mask]
        # Orthogonal Procrustes on normalized hidden states (parameter-free linear key alignment!)
        M = Xt.T @ Yt
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        W = U @ Vh  # [D, D] orthogonal map
        pred = F.normalize(X[lo:hi] @ W, dim=-1)
        sims = pred @ Y.T  # [fold_len, 200] against ALL 200 candidates!
        preds = sims.argmax(dim=1)
        targets = torch.arange(lo, hi)
        hits += int((preds == targets).sum().item())
    return {"cv_procrustes_r1_hits": hits, "cv_procrustes_r1": round(hits / N, 4)}


@torch.no_grad()
def extract_sequence_features(
    model: AutoModelForCausalLM,
    tok,
    texts: list[str],
    key_projs: dict[str, StandaloneKeyProj],
    device: str,
    use_chat_template: bool = False,
) -> dict:
    """
    Single pass over `texts` that extracts at every layer 0..23:
      - h_mean: [N, 24, 1024]
      - h_last: [N, 24, 1024]
      - For L18 Wk swept across all layers 0..23:
          wk18_norm_mean: mean_t(Wk_18(in_norm_18(h_t)))  [N, 24, 512]
          wk18_norm_last: Wk_18(in_norm_18(h_{-1}))       [N, 24, 512]
          wk18_raw_mean : Wk_18(h_mean)                   [N, 24, 512]
          wk18_raw_last : Wk_18(h_last)                   [N, 24, 512]
          feat18_mean   : mean_t(_feat_18(h_t))           [N, 24, 1088]
          feat18_last   : _feat_18(h_{-1})                [N, 24, 1088]
      - For native trained memory layers (L12, L18, L22):
          native_wk_mean[L], native_wk_last[L], native_feat_mean[L], native_feat_last[L],
          native_wq_last[L] (for TH statement -> EN question test!)
    """
    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    N = len(texts)

    h_mean = torch.zeros(N, n_layers, d_model)
    h_last = torch.zeros(N, n_layers, d_model)
    wk18_norm_mean = torch.zeros(N, n_layers, 512)
    wk18_norm_last = torch.zeros(N, n_layers, 512)
    feat18_mean = torch.zeros(N, n_layers, 1088)
    feat18_last = torch.zeros(N, n_layers, 1088)

    native_layers = {"L12": (12, key_projs["L12"]), "L18": (18, key_projs["L18"]), "L22": (22, key_projs["L22"])}
    native_out = {
        k: {
            "wk_norm_mean": torch.zeros(N, 512),
            "wk_norm_last": torch.zeros(N, 512),
            "wk_raw_mean": torch.zeros(N, 512),
            "wk_raw_last": torch.zeros(N, 512),
            "feat_k_mean": torch.zeros(N, 1088),
            "feat_k_last": torch.zeros(N, 1088),
            "feat_q_last": torch.zeros(N, 1088),
        }
        for k in native_layers
    }

    p18 = key_projs["L18"]

    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(li: int):
        def _hook(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[li] = t.detach().float().cpu()  # [1, T, D]
        return _hook

    for li, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_hook(make_hook(li)))

    # Precompute prefix/suffix token lengths if chat template is used
    if use_chat_template:
        marker = "___MSG_MARKER___"
        tmpl = tok.apply_chat_template(
            [{"role": "user", "content": marker}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        pre_str, suf_str = tmpl.split(marker)
        pre_len = len(tok(pre_str, add_special_tokens=False).input_ids)
        suf_len = len(tok(suf_str, add_special_tokens=False).input_ids)
    else:
        pre_len, suf_len = 0, 0

    try:
        for i, txt in enumerate(texts):
            captured.clear()
            if use_chat_template:
                full = tok.apply_chat_template(
                    [{"role": "user", "content": txt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids = tok(full, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            else:
                ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

            _ = model(input_ids=ids)
            T = ids.shape[1]
            c_lo = pre_len if use_chat_template else 0
            c_hi = max(c_lo + 1, T - suf_len) if use_chat_template else T

            for li in range(n_layers):
                seq = captured[li][0, c_lo:c_hi, :]  # [T_content, D]
                last_vec = seq[-1]                   # [D] (last content token)
                mean_vec = seq.mean(dim=0)           # [D]
                h_mean[i, li] = mean_vec
                h_last[i, li] = last_vec

                k_seq = p18.wk_normed(seq)           # [T_c, 512]
                wk18_norm_mean[i, li] = k_seq.mean(dim=0)
                wk18_norm_last[i, li] = k_seq[-1]

                fk_seq = p18.feat(seq, query=False)  # [T_c, 1088]
                feat18_mean[i, li] = fk_seq.mean(dim=0)
                feat18_last[i, li] = fk_seq[-1]

            for nk, (li_nat, proj) in native_layers.items():
                seq = captured[li_nat][0, c_lo:c_hi, :]
                full_last = captured[li_nat][0, -1, :]  # assistant generation prompt token if chat_template
                kn = proj.wk_normed(seq)
                kr = proj.wk_raw(seq)
                fk = proj.feat(seq, query=False)
                native_out[nk]["wk_norm_mean"][i] = kn.mean(dim=0)
                native_out[nk]["wk_norm_last"][i] = kn[-1]
                native_out[nk]["wk_raw_mean"][i] = kr.mean(dim=0)
                native_out[nk]["wk_raw_last"][i] = kr[-1]
                native_out[nk]["feat_k_mean"][i] = fk.mean(dim=0)
                native_out[nk]["feat_k_last"][i] = fk[-1]
                native_out[nk]["feat_q_last"][i] = proj.feat(full_last.unsqueeze(0), query=True)[0]
    finally:
        for h in handles:
            h.remove()

    # Also compute Wk_18(h_mean) and Wk_18(h_last) without in_norm for completeness
    wk18_raw_mean = p18.wk_raw(h_mean)
    wk18_raw_last = p18.wk_raw(h_last)

    return {
        "h_mean": h_mean,
        "h_last": h_last,
        "wk18_norm_mean": wk18_norm_mean,
        "wk18_norm_last": wk18_norm_last,
        "wk18_raw_mean": wk18_raw_mean,
        "wk18_raw_last": wk18_raw_last,
        "feat18_mean": feat18_mean,
        "feat18_last": feat18_last,
        "native": native_out,
    }


def main():
    pairs = [json.loads(l) for l in open(PAIRS_FILE, encoding="utf-8")]
    assert len(pairs) == 200, f"Expected 200 pairs, got {len(pairs)}"
    pure_idx = [i for i, p in enumerate(pairs) if p["subset"] == "pure_cross_script"]
    r2_idx = [i for i, p in enumerate(pairs) if p["subset"] == "multifact_r2"]
    print(f"[pairs] total={len(pairs)} | pure_cross_script={len(pure_idx)} | multifact_r2={len(r2_idx)}", flush=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[device] {device}", flush=True)

    # Check blank vs last_mem Wk equality
    st_blank = torch.load(CKPT_BLANK, map_location="cpu", weights_only=False)
    st_last = torch.load(CKPT_LAST, map_location="cpu", weights_only=False)
    wk_diff = float((st_blank["memory_layer.Wk.weight"] - st_last["memory_layer.Wk.weight"]).abs().max().item())
    print(f"[ckpt] v9big blank vs last_mem Wk max_diff = {wk_diff:.6e}", flush=True)

    key_projs = {
        "L12": StandaloneKeyProj(st_blank, "memory_layer_12"),
        "L18": StandaloneKeyProj(st_blank, "memory_layer"),
        "L22": StandaloneKeyProj(st_blank, "memory_layer_22"),
    }

    tok = load_exact_tokenizer(BASE_MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(str(BASE_MODEL_DIR), torch_dtype=torch.float32).to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers

    th_texts = [p["th"] for p in pairs]
    en_texts = [p["en"] for p in pairs]
    q_en_texts = [p["q_en"] for p in pairs]
    q_th_texts = [p["q_th"] for p in pairs]

    print("[extract] Plain sentences (TH & EN)...", flush=True)
    plain_th = extract_sequence_features(model, tok, th_texts, key_projs, device, use_chat_template=False)
    plain_en = extract_sequence_features(model, tok, en_texts, key_projs, device, use_chat_template=False)

    print("[extract] Chat-templated sentences & cross-lingual questions...", flush=True)
    chat_th = extract_sequence_features(model, tok, th_texts, key_projs, device, use_chat_template=True)
    chat_en = extract_sequence_features(model, tok, en_texts, key_projs, device, use_chat_template=True)
    chat_q_en = extract_sequence_features(model, tok, q_en_texts, key_projs, device, use_chat_template=True)
    chat_q_th = extract_sequence_features(model, tok, q_th_texts, key_projs, device, use_chat_template=True)

    # Layer-by-layer evaluation (0..23)
    layers_report = []
    pure_t = torch.tensor(pure_idx, dtype=torch.long)

    for li in range(n_layers):
        row = {
            "layer": li,
            # (1) Plain Raw Hidden State (All 200)
            "raw_mean": compute_metrics(plain_th["h_mean"][:, li], plain_en["h_mean"][:, li]),
            "raw_last": compute_metrics(plain_th["h_last"][:, li], plain_en["h_last"][:, li]),
            # (2) Pure 140 zero-lexical-overlap subset (crucial check against shared digits/names!)
            "pure140_raw_mean": compute_metrics(plain_th["h_mean"][pure_t, li], plain_en["h_mean"][pure_t, li]),
            "pure140_raw_last": compute_metrics(plain_th["h_last"][pure_t, li], plain_en["h_last"][pure_t, li]),
            # (3) Chat-templated content tokens
            "chat_mean": compute_metrics(chat_th["h_mean"][:, li], chat_en["h_mean"][:, li]),
            "chat_last": compute_metrics(chat_th["h_last"][:, li], chat_en["h_last"][:, li]),
            # (4) v9big memory_layer.Wk (L18) swept across all layers 0..23
            "wk18_in_norm_mean": compute_metrics(plain_th["wk18_norm_mean"][:, li], plain_en["wk18_norm_mean"][:, li]),
            "wk18_in_norm_last": compute_metrics(plain_th["wk18_norm_last"][:, li], plain_en["wk18_norm_last"][:, li]),
            "wk18_raw_mean": compute_metrics(plain_th["wk18_raw_mean"][:, li], plain_en["wk18_raw_mean"][:, li]),
            "wk18_raw_last": compute_metrics(plain_th["wk18_raw_last"][:, li], plain_en["wk18_raw_last"][:, li]),
            "feat18_mean": compute_metrics(plain_th["feat18_mean"][:, li], plain_en["feat18_mean"][:, li]),
            "feat18_last": compute_metrics(plain_th["feat18_last"][:, li], plain_en["feat18_last"][:, li]),
            # (5) What if we train a fresh linear Wk at Layer li? (5-fold CV Procrustes ceiling)
            "fresh_wk_ceiling_mean": cv_learned_wk_r1(plain_th["h_mean"][:, li], plain_en["h_mean"][:, li]),
            "fresh_wk_ceiling_last": cv_learned_wk_r1(plain_th["h_last"][:, li], plain_en["h_last"][:, li]),
            # (6) Statement TH -> Question EN retrieval (how cross-lingual QA actually works!)
            "stmt_th_to_q_en_mean": compute_metrics(chat_th["h_mean"][:, li], chat_q_en["h_mean"][:, li]),
        }
        layers_report.append(row)
        print(
            f"L{li:2d} | RawMean cos={row['raw_mean']['cos_raw']:.3f} R@1={row['raw_mean']['r1']*100:5.1f}% "
            f"(pure140={row['pure140_raw_mean']['r1']*100:5.1f}%) | "
            f"RawLast cos={row['raw_last']['cos_raw']:.3f} R@1={row['raw_last']['r1']*100:5.1f}% | "
            f"Wk18(norm) Mean R@1={row['wk18_in_norm_mean']['r1']*100:5.1f}% Last R@1={row['wk18_in_norm_last']['r1']*100:5.1f}% | "
            f"FreshWk-CV Mean={row['fresh_wk_ceiling_mean']['cv_procrustes_r1']*100:5.1f}%",
            flush=True,
        )

    # Native trained v9big memory layers evaluation (L12, L18, L22 with their own Wk/Wk2/Wq!)
    native_report = {}
    print("\n=== v9big Native Trained Memory Layers (Own in_norm + Wk / _feat) ===", flush=True)
    for nk in ["L12", "L18", "L22"]:
        nat_plain = {
            "wk_in_norm_mean": compute_metrics(plain_th["native"][nk]["wk_norm_mean"], plain_en["native"][nk]["wk_norm_mean"]),
            "wk_in_norm_last": compute_metrics(plain_th["native"][nk]["wk_norm_last"], plain_en["native"][nk]["wk_norm_last"]),
            "wk_raw_mean": compute_metrics(plain_th["native"][nk]["wk_raw_mean"], plain_en["native"][nk]["wk_raw_mean"]),
            "wk_raw_last": compute_metrics(plain_th["native"][nk]["wk_raw_last"], plain_en["native"][nk]["wk_raw_last"]),
            "feat_1088_mean": compute_metrics(plain_th["native"][nk]["feat_k_mean"], plain_en["native"][nk]["feat_k_mean"]),
            "feat_1088_last": compute_metrics(plain_th["native"][nk]["feat_k_last"], plain_en["native"][nk]["feat_k_last"]),
            "pure140_wk_in_norm_mean": compute_metrics(
                plain_th["native"][nk]["wk_norm_mean"][pure_t], plain_en["native"][nk]["wk_norm_mean"][pure_t]
            ),
            "pure140_wk_in_norm_last": compute_metrics(
                plain_th["native"][nk]["wk_norm_last"][pure_t], plain_en["native"][nk]["wk_norm_last"][pure_t]
            ),
            # Write key (TH fact) <-> Read query (EN question) in actual M feature space!
            "write_k_th_vs_read_q_en": compute_metrics(
                chat_th["native"][nk]["feat_k_mean"], chat_q_en["native"][nk]["feat_q_last"]
            ),
            # Compare same-language Write key (TH fact) <-> Read query (TH question)
            "write_k_th_vs_read_q_th": compute_metrics(
                chat_th["native"][nk]["feat_k_mean"], chat_q_th["native"][nk]["feat_q_last"]
            ),
        }
        native_report[nk] = nat_plain
        print(
            f"  {nk} | Wk(in_norm) Mean cos={nat_plain['wk_in_norm_mean']['cos_raw']:.3f} R@1={nat_plain['wk_in_norm_mean']['r1']*100:5.1f}% "
            f"| Last cos={nat_plain['wk_in_norm_last']['cos_raw']:.3f} R@1={nat_plain['wk_in_norm_last']['r1']*100:5.1f}% "
            f"| Feat1088 Mean R@1={nat_plain['feat_1088_mean']['r1']*100:5.1f}% "
            f"| Write(TH)->Query(EN) R@1={nat_plain['write_k_th_vs_read_q_en']['r1']*100:5.1f}% "
            f"(vs TH->TH {nat_plain['write_k_th_vs_read_q_th']['r1']*100:5.1f}%)",
            flush=True,
        )

    out_json = {
        "n_pairs": len(pairs),
        "n_pure_cross_script": len(pure_idx),
        "n_multifact_r2": len(r2_idx),
        "v9big_blank_vs_last_wk_max_diff": wk_diff,
        "layers": layers_report,
        "v9big_native_memory_layers": native_report,
    }
    json_path = OUT_DIR / "xling_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Saved full results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
