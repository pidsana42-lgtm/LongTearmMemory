"""
Task 2: Exact shift_key=True Key-Query Probe, Real M Associative & Generation Recall,
Causal Language-Agnostic Centering + Context Pooling, and L14..L18 Layer Sweep.

STRICT RULES:
  - Read-only w.r.t. train_nested.py, Model/, config.py, dataset/, results/.
  - Runs 100% locally on MPS/CPU (NO Modal, NO HuggingFace upload, NO API keys).
  - Writes outputs ONLY to LongTearmMemory/xling_lab/:
      * key_fix_results.json
      * KEY_FIX_SUMMARY_TH.md
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

sys.modules["bottleneck"] = None
sys.modules["numexpr"] = None
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import ProjectConfig  # noqa: E402
from Model.nested_memory import NestedMemoryLayer  # noqa: E402
from Model.qwen_memory import QwenMemoryWrapper  # noqa: E402
from train_nested import VARIANTS  # noqa: E402

PAIRS_FILE = OUT_DIR / "personal_facts_200.jsonl"
BASE_MODEL_DIR = ROOT / "base_model" / "Qwen3.5-0.8B"
CKPT_BLANK = ROOT / "ckpt_local" / "v9big" / "unified_nested_L18_v9big_blank_mem.pt"

CAPTURED_LAYERS = [12, 14, 15, 16, 17, 18, 22]
DIRECTIONS = [
    ("TH->TH", "th", "th"),
    ("TH->EN", "th", "en"),
    ("EN->EN", "en", "en"),
    ("EN->TH", "en", "th"),
]


def load_exact_tokenizer(model_dir: Path):
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    tok_json = model_dir / "tokenizer.json"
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
        print("[tokenizer] Loaded exact tokenizer.json PreTrainedTokenizerFast.", flush=True)
        return fast
    return tok


class KeyQueryProj(nn.Module):
    """Exact replica of NestedMemoryLayer's in_norm + Wk/Wq/Wk2/Wq2 + Wv with flexible causal hooks."""

    def __init__(self, state: dict, prefix: str, d_model: int = 1024, d_mem: int = 512, poly_dim: int = 24):
        super().__init__()
        self.poly_dim = poly_dim
        self.in_norm = nn.RMSNorm(d_model, dtype=torch.float32)
        self.Wk = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.Wq = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.Wv = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.Wk2 = nn.Linear(d_model, poly_dim, bias=False, dtype=torch.float32)
        self.Wq2 = nn.Linear(d_model, poly_dim, bias=False, dtype=torch.float32)

        with torch.no_grad():
            self.in_norm.weight.copy_(state[f"{prefix}.in_norm.weight"].float())
            self.Wk.weight.copy_(state[f"{prefix}.Wk.weight"].float())
            self.Wq.weight.copy_(state[f"{prefix}.Wq.weight"].float())
            self.Wv.weight.copy_(state[f"{prefix}.Wv.weight"].float())
            self.Wk2.weight.copy_(state[f"{prefix}.Wk2.weight"].float())
            self.Wq2.weight.copy_(state[f"{prefix}.Wq2.weight"].float())

    @torch.no_grad()
    def raw_feat_from_x(self, x: torch.Tensor, query: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (base [...,512], p2 [...,24], unnorm_feat_1088 [...,1088]) from already in_norm'ed x."""
        base = (self.Wq if query else self.Wk)(x)
        p2 = (self.Wq2 if query else self.Wk2)(x)
        p = F.normalize(p2, dim=-1)
        outer = (p.unsqueeze(-1) * p.unsqueeze(-2)).flatten(-2)
        unnorm = torch.cat([F.normalize(base, dim=-1), outer], dim=-1)
        return base, p2, unnorm

    @torch.no_grad()
    def feat_from_x(self, x: torch.Tensor, query: bool) -> torch.Tensor:
        _, _, unnorm = self.raw_feat_from_x(x, query=query)
        return F.normalize(unnorm, dim=-1)

    @torch.no_grad()
    def feat(self, h: torch.Tensor, query: bool) -> torch.Tensor:
        return self.feat_from_x(self.in_norm(h.float()), query=query)

    @torch.no_grad()
    def val(self, h: torch.Tensor) -> torch.Tensor:
        return self.Wv(self.in_norm(h.float()))


def retrieval_metrics(k_vecs: torch.Tensor, q_vecs: torch.Tensor, subset_idx: torch.Tensor | None = None) -> dict:
    """
    M writes (v_i k_i^T) and reads M q_j = sum_i v_i (k_i^T q_j).
    So for a query q_j, the retrieved weight on fact i is proportional to q_j^T k_i!
    We compute retrieval where QUERY q_j searches over all N CANDIDATE KEYS k_i:
      sim[j, i] = cos(q_j, k_i)
      R@1: argmax_i sim[j, i] == j
    """
    if subset_idx is not None:
        k_vecs = k_vecs[subset_idx]
        q_vecs = q_vecs[subset_idx]
    N = q_vecs.shape[0]
    kn = F.normalize(k_vecs.float(), dim=-1)
    qn = F.normalize(q_vecs.float(), dim=-1)
    sim = qn @ kn.T  # [N_query, N_key]

    diag = sim.diag()
    cos_pos = float(diag.mean().item())
    cos_neg = float((sim.sum().item() - diag.sum().item()) / max(N * (N - 1), 1))

    ar = torch.arange(N)
    hits1 = int((sim.argmax(dim=1) == ar).sum().item())
    hits5 = int((sim.topk(min(5, N), dim=1).indices == ar[:, None]).any(dim=1).sum().item())
    return {
        "n": N,
        "r1_hits": hits1,
        "r1": round(hits1 / N, 4),
        "r5": round(hits5 / N, 4),
        "cos_pos": round(cos_pos, 4),
        "cos_neg": round(cos_neg, 4),
        "cos_gap": round(cos_pos - cos_neg, 4),
    }


def eval_4dirs(k_by_lang: dict[str, torch.Tensor], q_by_lang: dict[str, torch.Tensor], subset_idx: torch.Tensor | None = None) -> dict:
    out = {}
    for dname, kl, ql in DIRECTIONS:
        out[dname] = retrieval_metrics(k_by_lang[kl], q_by_lang[ql], subset_idx=subset_idx)
    out["same_avg_r1"] = round(0.5 * (out["TH->TH"]["r1"] + out["EN->EN"]["r1"]), 4)
    out["cross_avg_r1"] = round(0.5 * (out["TH->EN"]["r1"] + out["EN->TH"]["r1"]), 4)
    out["all4_avg_r1"] = round(0.25 * sum(out[d]["r1"] for d, _, _ in DIRECTIONS), 4)
    return out


@torch.no_grad()
def extract_all_sequences(w: QwenMemoryWrapper, pairs: list[dict], layers_to_capture: list[int]) -> dict:
    """
    Runs base model (w.bypass_memory = True) once per sequence and records float32 hidden states
    for `layers_to_capture` along with exact token indices for value, pre-value, question-last,
    generation-prompt, and answer-prefix pre-value.
    """
    tok = w.tokenizer
    device = w.cfg.device
    w.model.eval()
    w.bypass_memory = True

    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(li: int):
        def _hk(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[li] = t[0].detach().to(dtype=torch.float16, device="cpu")  # [T, D] compact fp16 on CPU
        return _hk

    for li in layers_to_capture:
        handles.append(w.model.model.layers[li].register_forward_hook(make_hook(li)))

    def check_disk_and_mem(tag: str = ""):
        free_gb = shutil.disk_usage("/").free / (1024 ** 3)
        mps_gb = (torch.mps.driver_allocated_memory() / (1024 ** 3)) if device == "mps" else 0.0
        if free_gb < 15.0:
            raise RuntimeError(f"[SAFETY ABORT {tag}] Free disk dropped to {free_gb:.1f} GB (< 15 GB limit)!")
        return free_gb, mps_gb

    def run_text(txt: str) -> tuple[dict[int, torch.Tensor], list[tuple[int, int]]]:
        captured.clear()
        enc = tok(txt, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
        offsets = [tuple(x) for x in enc.offset_mapping[0].tolist()]
        _ = w.model(input_ids=enc.input_ids.to(device), use_cache=False)
        return {li: captured[li].clone() for li in layers_to_capture}, offsets

    data = {"th": [], "en": []}
    try:
        for i, p in enumerate(pairs):
            for lang in ("th", "en"):
                stmt = p[lang]
                val = p[f"val_{lang}"]
                q_txt = p[f"q_{lang}"]
                ans_txt = p[f"ans_{lang}"]
                gen_prefix = "คำตอบคือ " if lang == "th" else "The answer is "
                gen_ans_txt = gen_prefix + val

                # 1) Raw statement
                h_stmt_raw, off_sr = run_text(stmt)
                c0_sr = stmt.index(val)
                c1_sr = c0_sr + len(val)
                t_val0_sr = next(ti for ti, (a, b) in enumerate(off_sr) if b > c0_sr and a < c1_sr)
                t_pre_sr = max(0, t_val0_sr - 1)

                # 2) Chat-templated statement (exact memorize_text format)
                chat_stmt = tok.apply_chat_template(
                    [{"role": "user", "content": stmt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                h_stmt_chat, off_sc = run_text(chat_stmt)
                s_pos = chat_stmt.index(stmt)
                s_end = s_pos + len(stmt)
                c_toks_sc = [ti for ti, (a, b) in enumerate(off_sc) if b > s_pos and a < s_end]
                c_lo_sc, c_hi_sc = c_toks_sc[0], c_toks_sc[-1] + 1
                vc0_sc = s_pos + stmt.index(val)
                vc1_sc = vc0_sc + len(val)
                v_toks_sc = [ti for ti, (a, b) in enumerate(off_sc) if b > vc0_sc and a < vc1_sc]
                t_val0_sc = v_toks_sc[0]
                t_pre_sc = t_val0_sc - 1
                assert t_pre_sc >= 0 and off_sc[t_pre_sc][1] <= vc0_sc

                # 3) Raw question
                h_q_raw, off_qr = run_text(q_txt)
                t_q_raw_last = len(off_qr) - 1

                # 4) Chat-templated Question + Natural Assistant Answer (causal -> covers q_chat_last, gen_prompt, ans_pre_val!)
                q_prompt = tok.apply_chat_template(
                    [{"role": "user", "content": q_txt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                full_qa = q_prompt + ans_txt
                h_qa_chat, off_qa = run_text(full_qa)
                qp_pos = q_prompt.index(q_txt)
                qp_end = qp_pos + len(q_txt)
                q_toks_qa = [ti for ti, (a, b) in enumerate(off_qa) if b > qp_pos and a < qp_end]
                t_q_chat_last = q_toks_qa[-1]
                p_len_toks = len(tok(q_prompt, add_special_tokens=False).input_ids)
                t_gen_prompt = p_len_toks - 1
                av_c0 = len(q_prompt) + ans_txt.index(val)
                av_c1 = av_c0 + len(val)
                av_toks = [ti for ti, (a, b) in enumerate(off_qa) if b > av_c0 and a < av_c1]
                t_ans_val0 = av_toks[0]
                t_ans_pre_val = t_ans_val0 - 1
                assert t_ans_pre_val >= p_len_toks and off_qa[t_ans_pre_val][1] <= av_c0

                # Content mask for qa_chat: True on user question tokens AND assistant answer tokens (False on template tags)
                qa_content_mask = torch.zeros(len(off_qa), dtype=torch.bool)
                qa_content_mask[q_toks_qa[0] : q_toks_qa[-1] + 1] = True
                qa_content_mask[p_len_toks:] = True

                stmt_content_mask = torch.zeros(len(off_sc), dtype=torch.bool)
                stmt_content_mask[c_lo_sc:c_hi_sc] = True

                # 5) Chat-templated Question + Generic Prefix ("คำตอบคือ " / "The answer is ")
                full_gen_qa = q_prompt + gen_ans_txt
                h_gen_qa, off_gqa = run_text(full_gen_qa)
                gav_c0 = len(q_prompt) + gen_ans_txt.index(val)
                gav_c1 = gav_c0 + len(val)
                gav_toks = [ti for ti, (a, b) in enumerate(off_gqa) if b > gav_c0 and a < gav_c1]
                t_gen_ans_pre_val = gav_toks[0] - 1

                data[lang].append({
                    "stmt_raw": {"h": h_stmt_raw, "t_pre": t_pre_sr, "t_val0": t_val0_sr, "pos0": t_val0_sr == 0},
                    "stmt_chat": {
                        "h": h_stmt_chat,
                        "c_lo": c_lo_sc,
                        "c_hi": c_hi_sc,
                        "t_pre": t_pre_sc,
                        "t_val0": t_val0_sc,
                        "v_toks": v_toks_sc,
                        "content_mask": stmt_content_mask,
                    },
                    "q_raw": {"h": h_q_raw, "t_last": t_q_raw_last},
                    "qa_chat": {
                        "h": h_qa_chat,
                        "q_lo": q_toks_qa[0],
                        "t_q_last": t_q_chat_last,
                        "t_gen_prompt": t_gen_prompt,
                        "p_len": p_len_toks,
                        "t_ans_pre": t_ans_pre_val,
                        "t_ans_val0": t_ans_val0,
                        "content_mask": qa_content_mask,
                    },
                    "qa_generic": {"h": h_gen_qa, "t_ans_pre": t_gen_ans_pre_val},
                })
            if (i + 1) % 25 == 0:
                if device == "mps":
                    gc.collect()
                    torch.mps.empty_cache()
                free_gb, mps_gb = check_disk_and_mem(f"extract-{i+1}")
                print(f"  [extract] {i + 1}/{len(pairs)} pairs | mps_driver={mps_gb:.2f}GB | disk_free={free_gb:.1f}GB", flush=True)
    finally:
        for h in handles:
            h.remove()
        w.bypass_memory = False
    return data


# ==============================================================================
# Part 1: Shift-Key Exact Key-Query Alignment & Real M Value-Space Readout
# ==============================================================================
@torch.no_grad()
def run_part1_shift_key_alignment(data: dict, projs: dict[str, KeyQueryProj], pure_t: torch.Tensor) -> dict:
    layer_map = {"L12": 12, "L18": 18, "L22": 22}
    N = len(data["th"])
    out = {}

    for lname, li in layer_map.items():
        proj = projs[lname]
        vecs = {
            lang: {
                "k_raw_pre_val": torch.zeros(N, 1088),
                "k_chat_pre_val": torch.zeros(N, 1088),
                "k_chat_mean": torch.zeros(N, 1088),
                "q_raw_last": torch.zeros(N, 1088),
                "q_chat_q_last": torch.zeros(N, 1088),
                "q_chat_gen_prompt": torch.zeros(N, 1088),
                "q_ans_pre_val": torch.zeros(N, 1088),
                "q_generic_pre_val": torch.zeros(N, 1088),
            }
            for lang in ("th", "en")
        }
        for lang in ("th", "en"):
            for i in range(N):
                d = data[lang][i]
                sr = d["stmt_raw"]
                sc = d["stmt_chat"]
                qr = d["q_raw"]
                qa = d["qa_chat"]
                qg = d["qa_generic"]

                vecs[lang]["k_raw_pre_val"][i] = proj.feat(sr["h"][li][sr["t_pre"]], query=False)
                vecs[lang]["k_chat_pre_val"][i] = proj.feat(sc["h"][li][sc["t_pre"]], query=False)
                vecs[lang]["k_chat_mean"][i] = proj.feat(sc["h"][li][sc["c_lo"] : sc["c_hi"]], query=False).mean(dim=0)

                vecs[lang]["q_raw_last"][i] = proj.feat(qr["h"][li][qr["t_last"]], query=True)
                vecs[lang]["q_chat_q_last"][i] = proj.feat(qa["h"][li][qa["t_q_last"]], query=True)
                vecs[lang]["q_chat_gen_prompt"][i] = proj.feat(qa["h"][li][qa["t_gen_prompt"]], query=True)
                vecs[lang]["q_ans_pre_val"][i] = proj.feat(qa["h"][li][qa["t_ans_pre"]], query=True)
                vecs[lang]["q_generic_pre_val"][i] = proj.feat(qg["h"][li][qg["t_ans_pre"]], query=True)

        k_raw = {l: vecs[l]["k_raw_pre_val"] for l in ("th", "en")}
        k_chat = {l: vecs[l]["k_chat_pre_val"] for l in ("th", "en")}
        k_mean = {l: vecs[l]["k_chat_mean"] for l in ("th", "en")}

        out[lname] = {
            # (1.1a) Raw statement pre-val k vs Raw question last-token q
            "raw_k_pre_val__vs__q_raw_last": eval_4dirs(k_raw, {l: vecs[l]["q_raw_last"] for l in ("th", "en")}),
            # (1.1b) Chat statement pre-val k vs Chat question last content token (before <|im_end|>)
            "chat_k_pre_val__vs__q_chat_q_last": eval_4dirs(k_chat, {l: vecs[l]["q_chat_q_last"] for l in ("th", "en")}),
            # (1.1c) Diagnostic: Why Task 1 got 0% (k_mean vs q_gen_prompt & k_pre_val vs q_gen_prompt)
            "chat_k_mean__vs__q_gen_prompt_task1_repro": eval_4dirs(k_mean, {l: vecs[l]["q_chat_gen_prompt"] for l in ("th", "en")}),
            "chat_k_pre_val__vs__q_gen_prompt": eval_4dirs(k_chat, {l: vecs[l]["q_chat_gen_prompt"] for l in ("th", "en")}),
            # (1.2a) CRITICAL: Chat statement pre-val k vs Answer-prefix pre-val q (how M actually decodes!)
            "chat_k_pre_val__vs__q_ans_pre_val": eval_4dirs(k_chat, {l: vecs[l]["q_ans_pre_val"] for l in ("th", "en")}),
            "pure140_chat_k_pre_val__vs__q_ans_pre_val": eval_4dirs(
                k_chat, {l: vecs[l]["q_ans_pre_val"] for l in ("th", "en")}, subset_idx=pure_t
            ),
            # (1.2b) Generic answer prefix ("คำตอบคือ " / "The answer is ") pre-val q
            "chat_k_pre_val__vs__q_generic_pre_val": eval_4dirs(k_chat, {l: vecs[l]["q_generic_pre_val"] for l in ("th", "en")}),
        }
    return out


@torch.no_grad()
def eval_m_value_readout(
    mem_template: NestedMemoryLayer,
    data: dict,
    li: int,
    episodes: list[list[int]],
    feat_override=None,
) -> dict:
    """
    Simulates real NestedMemoryLayer online writes (with shift_key=True, omega_window=16, muon=True, neural gates)
    on CPU/MPS for either 1-fact episodes (200 x 1) or 8-fact packed episodes (25 x 8).
    Reads y = _mem_read(M, q) = M1 @ q and evaluates R@1 in value space against all 200 candidate v_true = Wv(in_norm(h_val0)).
    """
    mem = copy.deepcopy(mem_template).cpu().eval()
    N = len(data["th"])

    # Candidate ground-truth value vectors in value space (512-d): Wv(in_norm(h_val0))
    v_true = {lang: torch.zeros(N, mem.d_mem) for lang in ("th", "en")}
    for lang in ("th", "en"):
        for i in range(N):
            sc = data[lang][i]["stmt_chat"]
            h_v0 = sc["h"][li][sc["t_val0"]]
            v_true[lang][i] = mem.Wv(mem.in_norm(h_v0.float()))

    # Precompute custom features if feat_override is provided, else use exact mem.forward() + mem._feat()
    y_read_ans = {(wl, rl): torch.zeros(N, mem.d_mem) for _, wl, rl in DIRECTIONS}
    y_read_qlast = {(wl, rl): torch.zeros(N, mem.d_mem) for _, wl, rl in DIRECTIONS}

    for write_lang in ("th", "en"):
        for ep_indices in episodes:
            mem.reset_memory()
            ep_state = {"write_hist": [], "read_hist": {"th": [], "en": []}}
            for idx in ep_indices:
                sc = data[write_lang][idx]["stmt_chat"]
                h_in = sc["h"][li].unsqueeze(0)  # [1, T, D]
                if feat_override is None:
                    mem.online_update = True
                    _ = mem(h_in)
                else:
                    # Exact v9big online write loop using custom causal key feature `k_seq`
                    x = mem.in_norm(h_in.float())
                    g_write = torch.sigmoid(mem.gate_write(x))
                    k_seq = feat_override(x[0], sc, query=False, hist=ep_state["write_hist"]).unsqueeze(0)
                    v_seq = mem.Wv(x)
                    M, S, V, bx, bs = mem._current_state(1)
                    # Note: if feat_override already pooled [t-W..t-1] aligned to t_val, or produces token-aligned k,
                    # shift_key takes k[:, :-1] -> v[:, 1:] exactly as NestedMemoryLayer line 456!
                    k_s, v_s, xg, gw_pair, bx_src = k_seq[:, :-1], v_seq[:, 1:], x[:, 1:], g_write[:, 1:], x[:, :-1]
                    Tw = k_s.shape[1]
                    theta = torch.sigmoid(mem.gate_lr(xg)) * gw_pair * mem.max_lr
                    eta = torch.sigmoid(mem.gate_mom(xg))
                    alpha = torch.sigmoid(mem.gate_forget(xg)) * gw_pair * mem.max_forget
                    c = mem.omega_window
                    for _ in range(mem.inner_steps):
                        for t in range(Tw):
                            lo = max(0, t - c + 1)
                            kw, vw = k_s[:, lo : t + 1], v_s[:, lo : t + 1]
                            gw = gw_pair[:, lo : t + 1, 0]
                            err = torch.einsum("bij,bwj->bwi", M, kw) - vw
                            grad = 2.0 * torch.einsum("bw,bwi,bwj->bij", gw, err, kw) / kw.shape[1]
                            S = eta[:, t, :, None] * S - grad
                            M = (1.0 - alpha[:, t, :, None]) * M + theta[:, t, :, None] * mem._newton_schulz(S, mem.muon_steps)
                    mem._commit_state(M, S, V, bx, bs)

            # Now read out all facts in this episode in BOTH read languages (without mutating M)
            M_cur = mem.M.unsqueeze(0)  # [1, 512, 1088]
            for read_lang in ("th", "en"):
                for idx in ep_indices:
                    qa = data[read_lang][idx]["qa_chat"]
                    x_qa = mem.in_norm(qa["h"][li].float())
                    if feat_override is None:
                        q_ans = mem._feat(x_qa[qa["t_ans_pre"]].unsqueeze(0), query=True)
                        q_last = mem._feat(x_qa[qa["t_q_last"]].unsqueeze(0), query=True)
                    else:
                        q_seq = feat_override(x_qa, qa, query=True, hist=ep_state["read_hist"][read_lang])
                        q_ans = q_seq[qa["t_ans_pre"]].unsqueeze(0)
                        q_last = q_seq[qa["t_q_last"]].unsqueeze(0)
                    y_read_ans[(write_lang, read_lang)][idx] = mem._mem_read(M_cur, q_ans)[0]
                    y_read_qlast[(write_lang, read_lang)][idx] = mem._mem_read(M_cur, q_last)[0]

    res = {"vs_written_val_at_ans_pre": {}, "vs_target_val_at_ans_pre": {}, "vs_written_val_at_q_last": {}}
    for dname, wl, rl in DIRECTIONS:
        # Compare readout y against v_true of WRITTEN language (did M retrieve the stored value vector?)
        res["vs_written_val_at_ans_pre"][dname] = retrieval_metrics(v_true[wl], y_read_ans[(wl, rl)])
        # Compare readout y against v_true of TARGET language (is Wv also cross-lingually aligned?)
        res["vs_target_val_at_ans_pre"][dname] = retrieval_metrics(v_true[rl], y_read_ans[(wl, rl)])
        # Compare readout y at question-last token against v_true of WRITTEN language
        res["vs_written_val_at_q_last"][dname] = retrieval_metrics(v_true[wl], y_read_qlast[(wl, rl)])

    for group in res:
        g = res[group]
        g["same_avg_r1"] = round(0.5 * (g["TH->TH"]["r1"] + g["EN->EN"]["r1"]), 4)
        g["cross_avg_r1"] = round(0.5 * (g["TH->EN"]["r1"] + g["EN->TH"]["r1"]), 4)
    return res


@torch.no_grad()
def run_part1b_end2end_generation(w: QwenMemoryWrapper, pairs: list[dict], n_sample: int = 40, seed: int = 42) -> dict:
    """
    Stratified sample of 40 pairs (28 pure_cross_script across all categories + 12 multifact_r2).
    Runs actual w.memorize_text() + w.end_session() -> w.generate() in all 4 directions!
    """
    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = {}
    for p in pairs:
        by_cat.setdefault(p["category"], []).append(p)

    sampled = []
    # 2-3 per pure category (10 categories -> 28 items) + 12 from multifact_r2_sampled = 40 items
    pure_cats = [c for c in sorted(by_cat) if c != "multifact_r2_sampled"]
    for idx_c, c in enumerate(pure_cats):
        k_take = 3 if idx_c < 8 else 2
        sampled.extend(rng.sample(by_cat[c], k_take))
    sampled.extend(rng.sample(by_cat["multifact_r2_sampled"], 12))
    assert len(sampled) == n_sample

    w.bypass_memory = False
    w.model.eval()

    stats = {
        dname: {"n": n_sample, "exact_target_hits": 0, "alias_target_hits": 0, "any_lang_hits": 0, "samples": []}
        for dname, _, _ in DIRECTIONS
    }

    for idx_s, p in enumerate(sampled):
        for dname, wl, rl in DIRECTIONS:
            w.memory.reset_memory()
            w.memorize_text(p[wl])
            w.end_session()
            ans = w.generate(p[f"q_{rl}"], max_new_tokens=32, update_memory=False)
            ans_low = ans.lower()

            val_tgt = p[f"val_{rl}"].lower()
            aliases_tgt = [a.lower() for a in p[f"aliases_{rl}"]]
            aliases_src = [a.lower() for a in p[f"aliases_{wl}"]]

            exact_ok = val_tgt in ans_low
            alias_ok = exact_ok or any(a in ans_low for a in aliases_tgt)
            any_ok = alias_ok or any(a in ans_low for a in aliases_src)

            st = stats[dname]
            st["exact_target_hits"] += int(exact_ok)
            st["alias_target_hits"] += int(alias_ok)
            st["any_lang_hits"] += int(any_ok)
            if len(st["samples"]) < 10:
                st["samples"].append({
                    "id": p["id"],
                    "subset": p["subset"],
                    "told": p[wl],
                    "asked": p[f"q_{rl}"],
                    "want_target": p[f"val_{rl}"],
                    "want_source": p[f"val_{wl}"],
                    "got": ans[:100],
                    "alias_target_ok": alias_ok,
                    "any_lang_ok": any_ok,
                })
        if (idx_s + 1) % 10 == 0:
            print(f"  [gen40] {idx_s + 1}/{n_sample} pairs generated across 4 directions...", flush=True)

    w.memory.reset_memory()
    summary = {}
    for dname, _, _ in DIRECTIONS:
        st = stats[dname]
        n = st["n"]
        summary[dname] = {
            "n": n,
            "exact_target_hits": st["exact_target_hits"],
            "exact_target_r1": round(st["exact_target_hits"] / n, 4),
            "alias_target_hits": st["alias_target_hits"],
            "alias_target_r1": round(st["alias_target_hits"] / n, 4),
            "any_lang_hits": st["any_lang_hits"],
            "any_lang_r1": round(st["any_lang_hits"] / n, 4),
            "samples": st["samples"],
        }
    summary["same_avg_alias_r1"] = round(0.5 * (summary["TH->TH"]["alias_target_r1"] + summary["EN->EN"]["alias_target_r1"]), 4)
    summary["cross_avg_alias_r1"] = round(0.5 * (summary["TH->EN"]["alias_target_r1"] + summary["EN->TH"]["alias_target_r1"]), 4)
    summary["cross_avg_any_lang_r1"] = round(0.5 * (summary["TH->EN"]["any_lang_r1"] + summary["EN->TH"]["any_lang_r1"]), 4)
    return summary


# ==============================================================================
# Part 2 & Part 3: Causal Running Mean + Context Pooling + Layer Sweep
# ==============================================================================
def causal_running_mean_seq(vecs: torch.Tensor, mask: torch.Tensor | None = None, ema_beta: float = 0.0, hist: list[torch.Tensor] | None = None) -> torch.Tensor:
    """
    Strictly causal centering along sequence length T: out[t] = vecs[t] - mu[t],
    where mu[t] uses ONLY tokens <= t (and prior tokens in `hist` if within-episode!).
    Requires ZERO language knowledge!
    """
    T, D = vecs.shape
    out = torch.zeros_like(vecs)
    if ema_beta <= 0.0:
        if hist and len(hist) > 0:
            run_sum = hist[0].clone()
            run_cnt = float(hist[1].item())
        else:
            run_sum = torch.zeros(D, dtype=vecs.dtype)
            run_cnt = 0.0
        for t in range(T):
            use = True if mask is None else bool(mask[t].item())
            if use or run_cnt == 0.0:
                run_sum = run_sum + vecs[t]
                run_cnt += 1.0
            mu = run_sum / max(run_cnt, 1.0)
            out[t] = vecs[t] - mu
        if hist is not None:
            hist[:] = [run_sum, torch.tensor(run_cnt)]
    else:
        m = hist[0].clone() if (hist and len(hist) > 0) else None
        for t in range(T):
            use = True if mask is None else bool(mask[t].item())
            if m is None:
                m = vecs[t].clone()
            elif use:
                m = ema_beta * m + (1.0 - ema_beta) * vecs[t]
            out[t] = vecs[t] - m
        if hist is not None and m is not None:
            hist[:] = [m]
    return out


def causal_window_pool_seq(vecs: torch.Tensor, window: int, content_mask: torch.Tensor | None = None) -> torch.Tensor:
    """
    For each position t, averages up to `window` content tokens in [t - window + 1 .. t] (inclusive of t).
    Notice: when evaluated at t_pre = t_val0 - 1, this averages [t_val0 - window .. t_val0 - 1],
    so ZERO tokens from t_val0 onward ever enter the pool!
    """
    if window <= 1:
        return vecs
    T, D = vecs.shape
    out = torch.zeros_like(vecs)
    for t in range(T):
        lo = max(0, t - window + 1)
        sl = vecs[lo : t + 1]
        if content_mask is not None:
            m = content_mask[lo : t + 1]
            if m.any():
                out[t] = sl[m].mean(dim=0)
            else:
                out[t] = vecs[t]
        else:
            out[t] = sl.mean(dim=0)
    return out


@torch.no_grad()
def evaluate_method_on_layer(
    data: dict,
    proj: KeyQueryProj | None,
    li: int,
    episodes: list[list[int]],
    center_mode: str = "none",     # "none" | "turn_full" | "turn_content" | "turn_ema85" | "ep8_content" | "ep8_ema85" | "oracle_global"
    center_stage: str = "post_feat",  # "pre_wk" | "post_wk" | "post_feat" | "both"
    ctx_window: int = 1,           # 1 (t-1 single token) | 4 | 8
    pure_t: torch.Tensor | None = None,
) -> dict:
    """
    Evaluates a key/query extraction recipe on layer `li` across all 200 pairs & all 4 directions
    at BOTH `q_ans_pre_val` (1.2) and `q_chat_q_last` (1.1).
    If `proj is None`, evaluates Base Model raw hidden states (`F.normalize(h)`) directly!
    """
    N = len(data["th"])
    D_out = 1088 if proj is not None else data["th"][0]["stmt_chat"]["h"][li].shape[-1]

    k_vecs = {l: torch.zeros(N, D_out) for l in ("th", "en")}
    q_ans_vecs = {l: torch.zeros(N, D_out) for l in ("th", "en")}
    q_last_vecs = {l: torch.zeros(N, D_out) for l in ("th", "en")}

    use_ep = center_mode.startswith("ep8_")
    ema_beta = 0.85 if "ema85" in center_mode else 0.0
    use_mask = ("content" in center_mode) or ("ema85" in center_mode)

    def proc_seq(h_seq: torch.Tensor, mask: torch.Tensor, query: bool, hist_map: dict) -> torch.Tensor:
        if proj is None:
            z = h_seq.float()
            if center_mode not in ("none", "oracle_global"):
                z = causal_running_mean_seq(
                    z, mask if use_mask else None, ema_beta=ema_beta, hist=hist_map.get("h") if use_ep else None
                )
            z = causal_window_pool_seq(z, ctx_window, mask if ctx_window > 1 else None)
            return z  # normalized later or in oracle_global

        x = proj.in_norm(h_seq.float())
        if center_mode not in ("none", "oracle_global") and center_stage in ("pre_wk", "both"):
            x = causal_running_mean_seq(
                x, mask if use_mask else None, ema_beta=ema_beta, hist=hist_map.get("x") if use_ep else None
            )
        # Context pooling on x before Wk/Wq (exact fact_write style: xc = pool(x[t-W..t-1]), k = _feat(xc))!
        if ctx_window > 1:
            x = causal_window_pool_seq(x, ctx_window, mask)

        base = (proj.Wq if query else proj.Wk)(x)
        p2 = (proj.Wq2 if query else proj.Wk2)(x)

        if center_mode not in ("none", "oracle_global") and center_stage == "post_wk":
            base = causal_running_mean_seq(
                base, mask if use_mask else None, ema_beta=ema_beta, hist=hist_map.get("b") if use_ep else None
            )
            p2 = causal_running_mean_seq(
                p2, mask if use_mask else None, ema_beta=ema_beta, hist=hist_map.get("p") if use_ep else None
            )

        p = F.normalize(p2, dim=-1)
        outer = (p.unsqueeze(-1) * p.unsqueeze(-2)).flatten(-2)
        unnorm = torch.cat([F.normalize(base, dim=-1), outer], dim=-1)

        if center_mode not in ("none", "oracle_global") and center_stage in ("post_feat", "both"):
            unnorm = causal_running_mean_seq(
                unnorm, mask if use_mask else None, ema_beta=ema_beta, hist=hist_map.get("f") if use_ep else None
            )
        return F.normalize(unnorm, dim=-1)

    if center_mode == "oracle_global":
        # Collect uncentered pooled representations first, then subtract per-language global mean at `center_stage`
        for lang in ("th", "en"):
            if proj is None:
                raw_k, raw_qa, raw_ql = [], [], []
                for i in range(N):
                    sc, qa = data[lang][i]["stmt_chat"], data[lang][i]["qa_chat"]
                    hk = causal_window_pool_seq(sc["h"][li].float(), ctx_window, sc["content_mask"])[sc["t_pre"]]
                    hq_a = causal_window_pool_seq(qa["h"][li].float(), ctx_window, qa["content_mask"])[qa["t_ans_pre"]]
                    hq_l = causal_window_pool_seq(qa["h"][li].float(), ctx_window, qa["content_mask"])[qa["t_q_last"]]
                    raw_k.append(hk); raw_qa.append(hq_a); raw_ql.append(hq_l)
                tk, tqa, tql = torch.stack(raw_k), torch.stack(raw_qa), torch.stack(raw_ql)
                k_vecs[lang] = F.normalize(tk - tk.mean(0, keepdim=True), dim=-1)
                q_ans_vecs[lang] = F.normalize(tqa - tqa.mean(0, keepdim=True), dim=-1)
                q_last_vecs[lang] = F.normalize(tql - tql.mean(0, keepdim=True), dim=-1)
            else:
                xk_l, xqa_l, xql_l = [], [], []
                for i in range(N):
                    sc, qa = data[lang][i]["stmt_chat"], data[lang][i]["qa_chat"]
                    xk = causal_window_pool_seq(proj.in_norm(sc["h"][li].float()), ctx_window, sc["content_mask"])[sc["t_pre"]]
                    xqa = causal_window_pool_seq(proj.in_norm(qa["h"][li].float()), ctx_window, qa["content_mask"])[qa["t_ans_pre"]]
                    xql = causal_window_pool_seq(proj.in_norm(qa["h"][li].float()), ctx_window, qa["content_mask"])[qa["t_q_last"]]
                    xk_l.append(xk); xqa_l.append(xqa); xql_l.append(xql)
                xk_t, xqa_t, xql_t = torch.stack(xk_l), torch.stack(xqa_l), torch.stack(xql_l)
                if center_stage in ("pre_wk", "both"):
                    xk_t = xk_t - xk_t.mean(0, keepdim=True)
                    xqa_t = xqa_t - xqa_t.mean(0, keepdim=True)
                    xql_t = xql_t - xql_t.mean(0, keepdim=True)

                def _finish_oracle(xt: torch.Tensor, q_flag: bool) -> torch.Tensor:
                    base = (proj.Wq if q_flag else proj.Wk)(xt)
                    p2 = (proj.Wq2 if q_flag else proj.Wk2)(xt)
                    if center_stage == "post_wk":
                        base = base - base.mean(0, keepdim=True)
                        p2 = p2 - p2.mean(0, keepdim=True)
                    p = F.normalize(p2, dim=-1)
                    outer = (p.unsqueeze(-1) * p.unsqueeze(-2)).flatten(-2)
                    un = torch.cat([F.normalize(base, dim=-1), outer], dim=-1)
                    if center_stage in ("post_feat", "both"):
                        un = un - un.mean(0, keepdim=True)
                    return F.normalize(un, dim=-1)

                k_vecs[lang] = _finish_oracle(xk_t, False)
                q_ans_vecs[lang] = _finish_oracle(xqa_t, True)
                q_last_vecs[lang] = _finish_oracle(xql_t, True)
    else:
        for lang in ("th", "en"):
            for ep_indices in episodes:
                w_hist = {"h": [], "x": [], "b": [], "p": [], "f": []}
                r_hist = {"h": [], "x": [], "b": [], "p": [], "f": []}
                for idx in ep_indices:
                    sc = data[lang][idx]["stmt_chat"]
                    qa = data[lang][idx]["qa_chat"]
                    fk_seq = proc_seq(sc["h"][li], sc["content_mask"], query=False, hist_map=w_hist)
                    fq_seq = proc_seq(qa["h"][li], qa["content_mask"], query=True, hist_map=r_hist)
                    k_vecs[lang][idx] = F.normalize(fk_seq[sc["t_pre"]], dim=-1)
                    q_ans_vecs[lang][idx] = F.normalize(fq_seq[qa["t_ans_pre"]], dim=-1)
                    q_last_vecs[lang][idx] = F.normalize(fq_seq[qa["t_q_last"]], dim=-1)

    res = {
        "ans_pre_val": eval_4dirs(k_vecs, q_ans_vecs),
        "q_chat_last": eval_4dirs(k_vecs, q_last_vecs),
    }
    if pure_t is not None:
        res["pure140_ans_pre_val"] = eval_4dirs(k_vecs, q_ans_vecs, subset_idx=pure_t)
    return res


def main():
    t_start = time.time()
    pairs = [json.loads(l) for l in open(PAIRS_FILE, encoding="utf-8")]
    assert len(pairs) == 200
    pure_idx = [i for i, p in enumerate(pairs) if p["subset"] == "pure_cross_script"]
    pure_t = torch.tensor(pure_idx, dtype=torch.long)

    # Deterministic 25 episodes x 8 facts = 200 facts (shuffled across categories)
    rng_ep = random.Random(20261130)
    perm200 = list(range(200))
    rng_ep.shuffle(perm200)
    episodes_8 = [perm200[i : i + 8] for i in range(0, 200, 8)]
    episodes_1 = [[i] for i in range(200)]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[setup] device={device} | pairs={len(pairs)} (pure140={len(pure_idx)})", flush=True)

    cfg = ProjectConfig(
        base_model=str(BASE_MODEL_DIR),
        device=device,
        dtype=torch.float32,
        **VARIANTS["v9big"],
    )
    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
    w.tokenizer = load_exact_tokenizer(BASE_MODEL_DIR)

    st_blank = torch.load(CKPT_BLANK, map_location="cpu", weights_only=False)
    load_res = w.model.load_state_dict(st_blank, strict=False)
    assert len(load_res.unexpected_keys) == 0, f"Unexpected keys: {load_res.unexpected_keys}"
    print(f"[ckpt] Loaded {CKPT_BLANK.name} cleanly (0 unexpected keys; memory layers L12, L18, L22 active).", flush=True)

    projs = {
        "L12": KeyQueryProj(st_blank, "memory_layer_12"),
        "L18": KeyQueryProj(st_blank, "memory_layer"),
        "L22": KeyQueryProj(st_blank, "memory_layer_22"),
    }
    mem_mods = {
        "L12": (12, w.extra_memories[12]),
        "L18": (18, w.memory),
        "L22": (22, w.extra_memories[22]),
    }

    print("[step 1/4] Extracting exact token-level hidden states across layers [12,14,15,16,17,18,22]...", flush=True)
    seq_data = extract_all_sequences(w, pairs, CAPTURED_LAYERS)

    print("[step 2/4] Evaluating Part 1: Exact shift_key=True alignment & Real M value-space + E2E recall...", flush=True)
    part1_align = run_part1_shift_key_alignment(seq_data, projs, pure_t)
    for lname in ("L12", "L18", "L22"):
        r_ql = part1_align[lname]["chat_k_pre_val__vs__q_chat_q_last"]
        r_ap = part1_align[lname]["chat_k_pre_val__vs__q_ans_pre_val"]
        r_gp = part1_align[lname]["chat_k_pre_val__vs__q_generic_pre_val"]
        print(
            f"  [{lname} shift_key k(t-1)] "
            f"vs q_question_last: TH->TH={r_ql['TH->TH']['r1']*100:5.1f}% EN->EN={r_ql['EN->EN']['r1']*100:5.1f}% "
            f"TH->EN={r_ql['TH->EN']['r1']*100:5.1f}% EN->TH={r_ql['EN->TH']['r1']*100:5.1f}% | "
            f"vs q_ans_pre_val: TH->TH={r_ap['TH->TH']['r1']*100:5.1f}% EN->EN={r_ap['EN->EN']['r1']*100:5.1f}% "
            f"TH->EN={r_ap['TH->EN']['r1']*100:5.1f}% EN->TH={r_ap['EN->TH']['r1']*100:5.1f}% "
            f"(generic_prefix cross={r_gp['cross_avg_r1']*100:4.1f}%)",
            flush=True,
        )

    part1_m_readout = {}
    for lname, (li, m_mod) in mem_mods.items():
        m1 = eval_m_value_readout(m_mod, seq_data, li, episodes_1)
        m8 = eval_m_value_readout(m_mod, seq_data, li, episodes_8)
        part1_m_readout[lname] = {"single_fact_M": m1, "packed_8fact_M": m8}
        s1 = m1["vs_written_val_at_ans_pre"]
        s8 = m8["vs_written_val_at_ans_pre"]
        t1 = m1["vs_target_val_at_ans_pre"]
        print(
            f"  [{lname} M Readout y=M1@q_ans] "
            f"1-Fact vs v_written: TH->TH={s1['TH->TH']['r1']*100:5.1f}% EN->EN={s1['EN->EN']['r1']*100:5.1f}% "
            f"TH->EN={s1['TH->EN']['r1']*100:5.1f}% EN->TH={s1['EN->TH']['r1']*100:5.1f}% (vs v_target TH->EN={t1['TH->EN']['r1']*100:4.1f}%) | "
            f"8-Fact vs v_written: TH->TH={s8['TH->TH']['r1']*100:5.1f}% EN->EN={s8['EN->EN']['r1']*100:5.1f}% "
            f"TH->EN={s8['TH->EN']['r1']*100:5.1f}% EN->TH={s8['EN->TH']['r1']*100:5.1f}%",
            flush=True,
        )

    print("  [Part 1(b)] Running End-to-End Generation Recall on 40 stratified pairs x 4 directions...", flush=True)
    part1_gen40 = run_part1b_end2end_generation(w, pairs, n_sample=40, seed=42)
    print(
        f"  [E2E Gen40] "
        f"TH->TH={part1_gen40['TH->TH']['alias_target_r1']*100:5.1f}% (exact {part1_gen40['TH->TH']['exact_target_r1']*100:4.1f}%) | "
        f"EN->EN={part1_gen40['EN->EN']['alias_target_r1']*100:5.1f}% (exact {part1_gen40['EN->EN']['exact_target_r1']*100:4.1f}%) | "
        f"TH->EN={part1_gen40['TH->EN']['alias_target_r1']*100:5.1f}% (any_lang {part1_gen40['TH->EN']['any_lang_r1']*100:4.1f}%) | "
        f"EN->TH={part1_gen40['EN->TH']['alias_target_r1']*100:5.1f}% (any_lang {part1_gen40['EN->TH']['any_lang_r1']*100:4.1f}%)",
        flush=True,
    )

    # Free MPS memory from generation KV caches before fast CPU tensor sweeps
    if device == "mps":
        torch.mps.empty_cache()

    print("[step 3/4] Evaluating Part 2: Causal Running Mean & Context Pooling on L18 (and L12, L22)...", flush=True)
    part2_specs = [
        # (name, center_mode, center_stage, ctx_window)
        ("01_baseline_orig_t1", "none", "post_feat", 1),
        ("02_turn_causal_full_pre_wk_t1", "turn_full", "pre_wk", 1),
        ("03_turn_causal_content_pre_wk_t1", "turn_content", "pre_wk", 1),
        ("04_turn_causal_content_post_wk_t1", "turn_content", "post_wk", 1),
        ("05_turn_causal_content_post_feat_t1", "turn_content", "post_feat", 1),
        ("06_turn_ema85_pre_wk_t1", "turn_ema85", "pre_wk", 1),
        ("07_turn_ema85_post_feat_t1", "turn_ema85", "post_feat", 1),
        ("08_ep8_causal_pre_wk_t1", "ep8_content", "pre_wk", 1),
        ("09_ep8_causal_post_wk_t1", "ep8_content", "post_wk", 1),
        ("10_ep8_causal_post_feat_t1", "ep8_content", "post_feat", 1),
        ("11_ep8_causal_both_t1", "ep8_content", "both", 1),
        ("12_ep8_ema85_pre_wk_t1", "ep8_ema85", "pre_wk", 1),
        ("13_ep8_ema85_post_feat_t1", "ep8_ema85", "post_feat", 1),
        ("14_oracle_global_pre_wk_t1", "oracle_global", "pre_wk", 1),
        ("15_oracle_global_post_wk_t1", "oracle_global", "post_wk", 1),
        ("16_oracle_global_post_feat_t1", "oracle_global", "post_feat", 1),
        ("17_ctx_pool_w4_only", "none", "post_feat", 4),
        ("18_ctx_pool_w8_only", "none", "post_feat", 8),
        ("19_turn_causal_pre_wk_ctx_w4", "turn_content", "pre_wk", 4),
        ("20_turn_causal_pre_wk_ctx_w8", "turn_content", "pre_wk", 8),
        ("21_turn_causal_post_feat_ctx_w4", "turn_content", "post_feat", 4),
        ("22_turn_causal_post_feat_ctx_w8", "turn_content", "post_feat", 8),
        ("23_ep8_causal_pre_wk_ctx_w4", "ep8_content", "pre_wk", 4),
        ("24_ep8_causal_pre_wk_ctx_w8", "ep8_content", "pre_wk", 8),
        ("25_ep8_causal_post_wk_ctx_w8", "ep8_content", "post_wk", 8),
        ("26_ep8_causal_post_feat_ctx_w4", "ep8_content", "post_feat", 4),
        ("27_ep8_causal_post_feat_ctx_w8", "ep8_content", "post_feat", 8),
        ("28_ep8_causal_both_ctx_w8", "ep8_content", "both", 8),
        ("29_ep8_ema85_both_ctx_w8", "ep8_ema85", "both", 8),
        ("30_oracle_global_both_ctx_w8", "oracle_global", "both", 8),
    ]

    part2_results = {"L18": {}, "L12": {}, "L22": {}}
    for m_name, c_mode, c_stage, w_ctx in part2_specs:
        r18 = evaluate_method_on_layer(
            seq_data, projs["L18"], 18, episodes_8, center_mode=c_mode, center_stage=c_stage, ctx_window=w_ctx, pure_t=pure_t
        )
        part2_results["L18"][m_name] = r18
        ap = r18["ans_pre_val"]
        ql = r18["q_chat_last"]
        print(
            f"  [L18 {m_name:34s}] "
            f"ans_pre: Same={ap['same_avg_r1']*100:5.1f}% (TH={ap['TH->TH']['r1']*100:4.1f}/EN={ap['EN->EN']['r1']*100:4.1f}) "
            f"Cross={ap['cross_avg_r1']*100:5.1f}% (T2E={ap['TH->EN']['r1']*100:4.1f}/E2T={ap['EN->TH']['r1']*100:4.1f}) | "
            f"q_last Cross={ql['cross_avg_r1']*100:5.1f}%",
            flush=True,
        )

    # Also evaluate key causal specs on native L12 and L22
    key_subset_specs = [s for s in part2_specs if s[0].startswith(("01_", "08_", "10_", "16_", "17_", "18_", "22_", "24_", "27_", "28_"))]
    for lname, li in [("L12", 12), ("L22", 22)]:
        for m_name, c_mode, c_stage, w_ctx in key_subset_specs:
            part2_results[lname][m_name] = evaluate_method_on_layer(
                seq_data, projs[lname], li, episodes_8, center_mode=c_mode, center_stage=c_stage, ctx_window=w_ctx, pure_t=pure_t
            )

    # Verify top causal fixes INSIDE actual 8-fact M write & read on L18!
    def make_m_feat_override(proj: KeyQueryProj, c_mode: str, c_stage: str, w_ctx: int):
        use_ep_m = c_mode.startswith("ep8_")
        ema_b = 0.85 if "ema85" in c_mode else 0.0

        def _fn(x_in: torch.Tensor, meta: dict, query: bool, hist: list) -> torch.Tensor:
            # hist stores sub-histories [hx, hf]
            if not hist:
                hist.extend([[], []])
            mask = meta["content_mask"]
            x = x_in
            if c_mode != "none" and c_stage in ("pre_wk", "both"):
                x = causal_running_mean_seq(x, mask, ema_beta=ema_b, hist=hist[0] if use_ep_m else None)
            if w_ctx > 1:
                x = causal_window_pool_seq(x, w_ctx, mask)
            base = (proj.Wq if query else proj.Wk)(x)
            p2 = (proj.Wq2 if query else proj.Wk2)(x)
            p = F.normalize(p2, dim=-1)
            outer = (p.unsqueeze(-1) * p.unsqueeze(-2)).flatten(-2)
            un = torch.cat([F.normalize(base, dim=-1), outer], dim=-1)
            if c_mode != "none" and c_stage in ("post_feat", "both"):
                un = causal_running_mean_seq(un, mask, ema_beta=ema_b, hist=hist[1] if use_ep_m else None)
            return F.normalize(un, dim=-1)

        return _fn

    part2_m_verify = {}
    for label, cm, cs, wc in [
        ("orig_t1", "none", "post_feat", 1),
        ("ep8_causal_post_feat_t1", "ep8_content", "post_feat", 1),
        ("ctx_w8_only", "none", "post_feat", 8),
        ("turn_causal_both_ctx_w8", "turn_content", "both", 8),
        ("ep8_causal_post_feat_ctx_w8", "ep8_content", "post_feat", 8),
        ("ep8_causal_both_ctx_w8", "ep8_content", "both", 8),
    ]:
        ov = None if label == "orig_t1" else make_m_feat_override(projs["L18"], cm, cs, wc)
        m1_v = eval_m_value_readout(w.memory, seq_data, 18, episodes_1, feat_override=ov)
        m8_v = eval_m_value_readout(w.memory, seq_data, 18, episodes_8, feat_override=ov)
        part2_m_verify[label] = {"single_fact_M": m1_v, "packed_8fact_M": m8_v}
        s1 = m1_v["vs_written_val_at_ans_pre"]
        s8 = m8_v["vs_written_val_at_ans_pre"]
        print(
            f"  [L18 Real-M Verify {label:28s}] "
            f"1-Fact: Same={s1['same_avg_r1']*100:5.1f}% Cross={s1['cross_avg_r1']*100:5.1f}% | "
            f"8-Fact: Same={s8['same_avg_r1']*100:5.1f}% Cross={s8['cross_avg_r1']*100:5.1f}% "
            f"(T2E={s8['TH->EN']['r1']*100:4.1f}%/E2T={s8['EN->TH']['r1']*100:4.1f}%)",
            flush=True,
        )

    print("[step 4/4] Evaluating Part 3: Sweeping L18 Wk/Wq & Base Hidden States across L12, L14..L18...", flush=True)
    sweep_layers = [12, 14, 15, 16, 17, 18]
    part3_sweep = {}
    for li in sweep_layers:
        part3_sweep[f"L{li}"] = {
            # Using L18's trained in_norm + Wk/Wq/Wk2/Wq2 directly on layer li's hidden states
            "wk18_orig_t1": evaluate_method_on_layer(seq_data, projs["L18"], li, episodes_8, "none", "post_feat", 1, pure_t),
            "wk18_ep8_causal_post_feat_t1": evaluate_method_on_layer(
                seq_data, projs["L18"], li, episodes_8, "ep8_content", "post_feat", 1, pure_t
            ),
            "wk18_ctx_w8_only": evaluate_method_on_layer(seq_data, projs["L18"], li, episodes_8, "none", "post_feat", 8, pure_t),
            "wk18_ep8_causal_both_ctx_w8": evaluate_method_on_layer(
                seq_data, projs["L18"], li, episodes_8, "ep8_content", "both", 8, pure_t
            ),
            # Underlying Base Model hidden state h at layer li (shows true layer geometry before Wk18 basis mismatch!)
            "base_h_orig_t1": evaluate_method_on_layer(seq_data, None, li, episodes_8, "none", "pre_wk", 1, pure_t),
            "base_h_ep8_causal_t1": evaluate_method_on_layer(seq_data, None, li, episodes_8, "ep8_content", "pre_wk", 1, pure_t),
            "base_h_ctx_w8_only": evaluate_method_on_layer(seq_data, None, li, episodes_8, "none", "pre_wk", 8, pure_t),
            "base_h_ep8_causal_ctx_w8": evaluate_method_on_layer(seq_data, None, li, episodes_8, "ep8_content", "pre_wk", 8, pure_t),
        }
        r_o = part3_sweep[f"L{li}"]["wk18_orig_t1"]["ans_pre_val"]
        r_f = part3_sweep[f"L{li}"]["wk18_ep8_causal_both_ctx_w8"]["ans_pre_val"]
        b_o = part3_sweep[f"L{li}"]["base_h_orig_t1"]["ans_pre_val"]
        b_f = part3_sweep[f"L{li}"]["base_h_ep8_causal_ctx_w8"]["ans_pre_val"]
        print(
            f"  [Sweep L{li:2d}] "
            f"Wk18 orig: Same={r_o['same_avg_r1']*100:5.1f}% Cross={r_o['cross_avg_r1']*100:5.1f}% -> "
            f"Wk18+Causal+W8: Same={r_f['same_avg_r1']*100:5.1f}% Cross={r_f['cross_avg_r1']*100:5.1f}% "
            f"(T2E={r_f['TH->EN']['r1']*100:4.1f}/E2T={r_f['EN->TH']['r1']*100:4.1f}) | "
            f"Base-h t1 Cross={b_o['cross_avg_r1']*100:5.1f}% -> Base-h+Causal+W8 Cross={b_f['cross_avg_r1']*100:5.1f}% "
            f"(T2E={b_f['TH->EN']['r1']*100:4.1f}/E2T={b_f['EN->TH']['r1']*100:4.1f})",
            flush=True,
        )

    out_json = {
        "meta": {
            "n_pairs": len(pairs),
            "n_pure_cross_script": len(pure_idx),
            "n_gen_sample": 40,
            "checkpoint": str(CKPT_BLANK),
            "elapsed_sec": round(time.time() - t_start, 1),
        },
        "part1_shift_key_alignment": part1_align,
        "part1_m_value_readout": part1_m_readout,
        "part1_end2end_generation_40": part1_gen40,
        "part2_causal_and_pooling": part2_results,
        "part2_real_m_verification_L18": part2_m_verify,
        "part3_layer_sweep_L12_L14_to_L18": part3_sweep,
    }
    json_path = OUT_DIR / "key_fix_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)
    print(f"\n[ALL DONE] Saved complete Task 2 results to {json_path} in {out_json['meta']['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
