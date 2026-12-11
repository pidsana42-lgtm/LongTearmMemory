"""
Task 4: Deep Error Taxonomy & Bottleneck Analysis for v8 and v9big.

Strictly read-only with respect to train_nested.py, Model/, config.py, dataset/, results/.
Writes all outputs to LongTearmMemory/agy_lab/error_analysis/:
  - error_analysis_report.json
  - live_predictions_v8_v9big.jsonl
  - REPORT_TH.md
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Avoid broken optional numpy1 C-extensions in Anaconda & offline local model load
sys.modules["bottleneck"] = None
sys.modules["numexpr"] = None
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from transformers import PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import ProjectConfig
from Model.qwen_memory import QwenMemoryWrapper

AGY_DIR = Path(__file__).resolve().parent
OUT_DIR = AGY_DIR / "error_analysis"
BASE_MODEL_DIR = ROOT / "base_model" / "Qwen3.5-0.8B"

CLASSIFY_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-26b-a4b-it",
    "gemini-flash-lite-latest",
    "gemma-4-31b-it",
]

ABSTAIN_PATTERNS = [
    "ไม่เคยบอก", "ไม่ได้บอก", "ยังไม่เคย", "ไม่มีข้อมูล", "ไม่สามารถเข้าถึง",
    "ขออภัยครับ", "ขออภัยค่ะ", "ไม่สามารถตอบ", "ไม่ทราบ", "จำไม่ได้",
    "don't have access", "haven't mentioned", "did not mention", "didn't tell",
    "no information", "cannot access", "i don't know",
]


def load_gemini_clients():
    for line in open(ROOT / ".env", encoding="utf-8"):
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v.strip().strip('"'))
    from google import genai
    from google.genai import types

    keys = [
        k.strip()
        for k in (os.environ.get("GEMINI_API_KEYS", "") + "," + os.environ.get("GEMINI_API_KEY", "")).split(",")
        if k.strip()
    ]
    return [
        genai.Client(api_key=k, http_options=types.HttpOptions(timeout=60000))
        for k in dict.fromkeys(keys)
    ]


def _openrouter_fallback(prompt: str, model: str = "google/gemini-2.5-flash-lite") -> str:
    import urllib.request

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise RuntimeError("No OPENROUTER_API_KEY")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    r = json.load(urllib.request.urlopen(req, timeout=90))
    return r["choices"][0]["message"]["content"]


def fix_local_tokenizer(wrapper: QwenMemoryWrapper, model_dir: Path) -> None:
    tok_json = model_dir / "tokenizer.json"
    if tok_json.exists():
        fast = PreTrainedTokenizerFast(
            tokenizer_file=str(tok_json),
            eos_token=wrapper.tokenizer.eos_token,
            pad_token=wrapper.tokenizer.pad_token,
            bos_token=wrapper.tokenizer.bos_token,
            unk_token=wrapper.tokenizer.unk_token,
        )
        fast.chat_template = wrapper.tokenizer.chat_template
        wrapper.tokenizer = fast


def build_wrapper(variant: str, ckpt_path: Path, device: str) -> QwenMemoryWrapper:
    if variant == "v8":
        # v8 = v5e architecture: L18 + extra (10,), d_mem=256, v3_atlas
        cfg = ProjectConfig(
            base_model=str(BASE_MODEL_DIR),
            device=device,
            dtype=torch.float32,
            mem_shift_key=True,
            mem_res_rel=True,
            mem_poly_dim=24,
            mem_omega_window=16,
            mem_muon=True,
            mem_inner_steps=1,
            mem_d_mem=256,
            mem_extra_layers=(10,),
        )
    elif variant == "v9big":
        cfg = ProjectConfig(
            base_model=str(BASE_MODEL_DIR),
            device=device,
            dtype=torch.float32,
            mem_shift_key=True,
            mem_res_rel=True,
            mem_poly_dim=24,
            mem_omega_window=16,
            mem_muon=True,
            mem_inner_steps=1,
            mem_d_mem=512,
            mem_extra_layers=(12, 22),
        )
    else:
        raise ValueError(f"Unknown variant {variant}")

    w = QwenMemoryWrapper(cfg=cfg, memory_type="nested")
    fix_local_tokenizer(w, BASE_MODEL_DIR)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    missing, unexpected = w.model.load_state_dict(state, strict=False)
    mem_miss = [k for k in missing if "memory_layer" in k]
    print(f"[load {variant}] tensors={len(state)} | mem_missing={len(mem_miss)} | unexpected={len(unexpected)}", flush=True)
    w.model.eval()
    return w


def _named_mem_layers(w: QwenMemoryWrapper) -> list[tuple[str, torch.nn.Module]]:
    items = [(f"L{w.hook_layer_idx}", w.memory)]
    for li, mod in sorted(getattr(w, "extra_memories", {}).items()):
        items.append((f"L{li}", mod))
    return sorted(items, key=lambda x: int(x[0][1:]))


@torch.no_grad()
def feed_msg(w: QwenMemoryWrapper, text: str) -> dict:
    chat = w.tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = w.tokenizer(chat, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=220).input_ids.to(w.cfg.device)
    w.model.eval()
    w.memory.online_update = True
    w.bypass_memory = False
    w.model(input_ids=ids)
    gw = float(w.memory.last_write_gate.mean().item()) if w.memory.last_write_gate is not None else 0.0
    gw_max = float(w.memory.last_write_gate.max().item()) if w.memory.last_write_gate is not None else 0.0
    gw_layers = {}
    for lname, mod in _named_mem_layers(w):
        if getattr(mod, "last_write_gate", None) is not None:
            gw_layers[lname] = round(float(mod.last_write_gate.mean().item()), 4)
    return {"gw_mean": gw, "gw_max": gw_max, "gw_layers": gw_layers}


@torch.no_grad()
def ask_q(w: QwenMemoryWrapper, q: str, max_new_tokens: int = 56) -> tuple[str, dict]:
    chat = w.tokenizer.apply_chat_template(
        [{"role": "user", "content": q}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = w.tokenizer(chat, return_tensors="pt", add_special_tokens=False).input_ids.to(w.cfg.device)
    w.memory.online_update = False
    w.bypass_memory = False
    w.model(input_ids=ids)
    gr_mean = float(w.memory.last_gate.mean().item()) if w.memory.last_gate is not None else 0.0
    gr_last = float(w.memory.last_gate[0, -1, 0].item()) if w.memory.last_gate is not None else 0.0
    gr_layers = {}
    gr_last_layers = {}
    for lname, mod in _named_mem_layers(w):
        if getattr(mod, "last_gate", None) is not None:
            gr_layers[lname] = round(float(mod.last_gate.mean().item()), 4)
            gr_last_layers[lname] = round(float(mod.last_gate[0, -1, 0].item()), 4)
    ans = w.generate(q, max_new_tokens=max_new_tokens, update_memory=False)
    return ans, {
        "gr_mean": round(gr_mean, 4),
        "gr_last": round(gr_last, 4),
        "gr_layers": gr_layers,
        "gr_last_layers": gr_last_layers,
    }


def fact_bucket(n: int) -> str:
    if n <= 1:
        return "mf_1"
    if n <= 3:
        return "mf_2_3"
    if n <= 5:
        return "mf_4_5"
    return "mf_6_8"


def rule_preclassify(q: str, want: str, got: str, other_vals: list[str], old_vals: list[str] | None = None) -> str | None:
    g = got.strip()
    gl = g.lower()
    wl = want.strip().lower()
    if wl and wl in gl:
        return "correct_exact"
    if not g:
        return "abstain_no_recall"
    if old_vals and any(ov.lower() in gl for ov in old_vals if ov):
        return "stale_old_value"
    if any(ov.lower() in gl for ov in other_vals if ov and len(ov) >= 2 and ov.lower() != wl):
        return "intra_episode_collision"
    if any(p in gl for p in ABSTAIN_PATTERNS) and len(g) < 120:
        return "abstain_no_recall"
    return None


CLASSIFY_PROMPT = """Classify each failed memory-QA prediction into EXACTLY ONE root-cause category:

Categories:
- "false_error_semantic_or_script": The model ACTUALLY remembered the right fact/number/entity, e.g. translated "13 ปี" -> "13 years old", or transliterated Thai<->English phonetically ("มาร์ค" -> "Marke"), or close paraphrase!
- "intra_episode_collision": Answered using a DIFFERENT fact/entity that belonged to another item in the same user session (`other_facts_in_episode`).
- "stale_old_value": Answered an outdated/previous value instead of the updated value (e.g. old date, old city, old job).
- "abstain_no_recall": Explicitly said the user never told it / cannot access personal info / apologized without answering.
- "corrupted_partial_value": Retrieved a partially right string/number/code with corrupted digits/characters (e.g. 67416841 vs 67846848, ผโญุทเ vs ผโญุทเระ, Mariska vs มาร์ค when garbled).
- "wrong_entity_confabulation": Confidently stated a specific WRONG name/city/version/brand NOT in the episode (hallucinated entity/number, e.g. "Tony" instead of "ตุ๊กตา", "Paris" instead of "Tokyo", "Python" instead of "TypeScript").
- "generic_advice_ignoring_memory": Gave generic assistant advice/instructions/lists without using the personal fact at all (common on indirect questions).
- "echo_or_degenerate": Merely echoed the question back without answering, or produced broken/unrelated text.

Items:
{items_json}

Return ONLY a JSON array of objects:
[{{"idx": 0, "category": "...", "note": "very brief reason"}}]"""


def gemini_classify_failures(clients: list, items: list[dict]) -> dict[int, dict]:
    out = {}
    batch_size = 25
    batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]

    def _work(bi_b):
        bi, b = bi_b
        payload = [
            {
                "idx": x["idx"],
                "form": x.get("form", ""),
                "q": x["q"],
                "want": x["want"],
                "got": x["got"][:220],
                "other_facts_in_episode": x.get("other_vals", [])[:7],
                "must_not_old": x.get("old_vals", []),
            }
            for x in b
        ]
        prompt = CLASSIFY_PROMPT.format(items_json=json.dumps(payload, ensure_ascii=False, indent=2))
        max_attempts = 8
        for attempt in range(max_attempts):
            c = clients[(bi + attempt) % len(clients)]
            mname = CLASSIFY_MODELS[(bi + attempt) % len(CLASSIFY_MODELS)]
            try:
                if attempt == max_attempts - 1:
                    txt = _openrouter_fallback(prompt)
                else:
                    resp = c.models.generate_content(model=mname, contents=prompt)
                    txt = resp.text or ""
                m = re.search(r"```(?:json)?\s*(\[.*\])\s*```", txt, re.S) or re.search(r"(\[\s*\{.*\}\s*\])", txt, re.S)
                if not m:
                    raise ValueError("No JSON array")
                arr = json.loads(m.group(1))
                return {int(r["idx"]): r for r in arr if isinstance(r, dict) and "idx" in r}
            except Exception as ex:
                err_msg = re.sub(r"AIza[0-9A-Za-z_-]+", "[REDACTED]", str(ex))
                print(f"  [classify retry {attempt+1}] batch={bi} model={mname}: {type(ex).__name__}: {err_msg[:75]}", flush=True)
                time.sleep(2 * (attempt + 1))
        return {}

    with ThreadPoolExecutor(max_workers=3) as ex:
        for d in ex.map(_work, enumerate(batches)):
            out.update(d)
    return out


def collect_logged_samples() -> list[dict]:
    samples = []
    # 1. eval_v8.json
    ev8 = json.loads((AGY_DIR / "inputs" / "eval_v8.json").read_text(encoding="utf-8"))["v8"]
    for s in ev8.get("mf_samples", []):
        samples.append({"source": "eval_v8.mf_samples", "model": "v8", "bucket": s["bucket"], "form": "mixed_mf",
                        "q": s["q"], "want": s["want"], "got": s["got"], "other_vals": []})
    for s in ev8.get("natural_probe_rows", []):
        samples.append({"source": "eval_v8.natural_probe", "model": "v8", "bucket": "natural_9facts", "form": "direct",
                        "q": s["q"], "want": s["want"], "got": s["got"], "other_vals": []})

    # 2. train_log_v8.json (step 200)
    tv8 = json.loads((AGY_DIR / "inputs" / "train_log_v8.json").read_text(encoding="utf-8"))
    chk_v8 = tv8["checks"][-1]
    for s in chk_v8.get("samples", []):
        samples.append({"source": "train_log_v8.step200", "model": "v8", "bucket": f"{s['suite']}_{'long' if s['long'] else 'short'}",
                        "form": "direct", "q": s["q"], "want": s["want"], "got": s["got"], "other_vals": []})
    for s in chk_v8.get("mf_samples", []):
        samples.append({"source": "train_log_v8.mf_step200", "model": "v8", "bucket": s["bucket"], "form": "mixed_mf",
                        "q": s["q"], "want": s["want"], "got": s["got"], "other_vals": []})

    # 3. train_log_v9big_a3.json (step 100)
    tv9 = json.loads((ROOT / "results" / "train_log_v9big_a3.json").read_text(encoding="utf-8"))
    chk_v9 = tv9["checks"][-1]
    for s in chk_v9.get("samples", []):
        samples.append({"source": "train_log_v9big_a3.step100", "model": "v9big", "bucket": f"{s['suite']}_{'long' if s['long'] else 'short'}",
                        "form": "direct", "q": s["q"], "want": s["want"], "got": s["got"], "other_vals": []})
    for s in chk_v9.get("mf_samples", []):
        samples.append({"source": "train_log_v9big_a3.mf_step100", "model": "v9big", "bucket": s["bucket"], "form": "mixed_mf",
                        "q": s["q"], "want": s["want"], "got": s["got"], "other_vals": []})

    # 4. train_log_v8mh.json (step 100)
    tv8mh = json.loads((AGY_DIR / "inputs" / "train_log_v8mh.json").read_text(encoding="utf-8"))
    if tv8mh.get("checks"):
        chk_mh = tv8mh["checks"][-1]
        for s in chk_mh.get("samples", []):
            samples.append({"source": "train_log_v8mh.step100", "model": "v8mh", "bucket": f"{s['suite']}_{'long' if s['long'] else 'short'}",
                            "form": "direct", "q": s["q"], "want": s["want"], "got": s["got"], "other_vals": []})
        for s in chk_mh.get("mf_samples", []):
            samples.append({"source": "train_log_v8mh.mf", "model": "v8mh", "bucket": s["bucket"], "form": "mixed_mf",
                            "q": s["q"], "want": s["want"], "got": s["got"], "other_vals": []})
    return samples


def run_live_slice(device: str) -> list[dict]:
    """Run stratified multifact_test_r2 + mnc_test slice on both v8 and v9big to get exact form x bucket x gate data."""
    r2_rows = [json.loads(l) for l in open(ROOT / "dataset" / "multifact_test_r2.jsonl", encoding="utf-8")]
    by_b = defaultdict(list)
    for r in r2_rows:
        by_b[fact_bucket(len(r["facts"]))].append(r)

    # Pick balanced TH & EN episodes per bucket: 6 from mf_1, 5 from mf_2_3, 4 from mf_4_5, 3 from mf_6_8
    selected_mf = (
        by_b["mf_1"][:6]
        + by_b["mf_2_3"][:5]
        + by_b["mf_4_5"][:4]
        + by_b["mf_6_8"][:3]
    )

    mnc_rows = [json.loads(l) for l in open(ROOT / "dataset" / "mnc_test.jsonl", encoding="utf-8")]
    by_kind = defaultdict(list)
    for r in mnc_rows:
        by_kind[r["kind"]].append(r)
    selected_mnc = by_kind["update"][:8] + by_kind["implicit"][:6] + by_kind["aggregate"][:6]

    models_spec = [
        ("v8", ROOT / "ckpt_local" / "v8" / "unified_nested_L18_v8_blank_mem.pt"),
        ("v9big", ROOT / "ckpt_local" / "v9big" / "unified_nested_L18_v9big_blank_mem.pt"),
    ]

    all_preds = []
    for variant, ckpt_path in models_spec:
        print(f"\n=== Live Diagnostic Eval: {variant} ===", flush=True)
        w = build_wrapper(variant, ckpt_path, device)

        # 1) Multi-fact across buckets & 4 question forms
        for ep_i, ep in enumerate(selected_mf):
            w.memory.reset_memory()
            feed_infos = [feed_msg(w, m) for m in ep["messages"]]
            gws = [fi["gw_mean"] for fi in feed_infos]
            gw_maxs = [fi["gw_max"] for fi in feed_infos]
            gw_layer_acc = defaultdict(list)
            for fi in feed_infos:
                for lk, lv in fi["gw_layers"].items():
                    gw_layer_acc[lk].append(lv)
            gw_layers_mean = {lk: round(sum(vs) / len(vs), 4) for lk, vs in gw_layer_acc.items()}

            w.end_session()
            m_norm = float(w.memory.M.norm().item())
            m_norm_layers = {lname: round(float(mod.M.norm().item()), 3) for lname, mod in _named_mem_layers(w)}
            bname = fact_bucket(len(ep["facts"]))
            all_vals = [f["value"] for f in ep["facts"]]

            for f_i, f in enumerate(ep["facts"]):
                other_vals = [v for j, v in enumerate(all_vals) if j != f_i]
                forms_list = [("direct", f["question"])]
                for fk in ("paraphrase", "cross", "indirect"):
                    if fk in f.get("forms", {}):
                        forms_list.append((fk, f["forms"][fk]["q"]))
                for form_name, q_text in forms_list:
                    got, gr_info = ask_q(w, q_text)
                    all_preds.append({
                        "source": "live_multifact_r2",
                        "model": variant,
                        "ep_idx": ep_i,
                        "lang": ep.get("lang", "th"),
                        "n_facts": len(ep["facts"]),
                        "bucket": bname,
                        "form": form_name,
                        "q": q_text,
                        "want": f["value"],
                        "got": got,
                        "other_vals": other_vals,
                        "old_vals": [],
                        "gw_mean": round(sum(gws) / max(len(gws), 1), 4),
                        "gw_max": round(max(gw_maxs) if gw_maxs else 0.0, 4),
                        "gw_layers": gw_layers_mean,
                        "m_norm": round(m_norm, 3),
                        "m_norm_layers": m_norm_layers,
                        **gr_info,
                    })
            print(f"  [{variant}] multifact ep {ep_i+1}/{len(selected_mf)} ({bname}, {len(ep['facts'])} facts) M_norm={m_norm:.2f}", flush=True)

        # 2) MNC slice (update, implicit, aggregate)
        for ep_i, ep in enumerate(selected_mnc):
            w.memory.reset_memory()
            feed_infos = []
            for s in ep["sessions"]:
                for m in s:
                    feed_infos.append(feed_msg(w, m))
                w.end_session()
            gws = [fi["gw_mean"] for fi in feed_infos]
            gw_maxs = [fi["gw_max"] for fi in feed_infos]
            gw_layer_acc = defaultdict(list)
            for fi in feed_infos:
                for lk, lv in fi["gw_layers"].items():
                    gw_layer_acc[lk].append(lv)
            gw_layers_mean = {lk: round(sum(vs) / len(vs), 4) for lk, vs in gw_layer_acc.items()}

            m_norm = float(w.memory.M.norm().item())
            m_norm_layers = {lname: round(float(mod.M.norm().item()), 3) for lname, mod in _named_mem_layers(w)}
            got, gr_info = ask_q(w, ep["question"])
            exact_ok = any(m.lower() in got.lower() for m in ep["must"]) and not any(
                m.lower() in got.lower() for m in ep.get("must_not", [])
            )
            all_preds.append({
                "source": "live_mnc",
                "model": variant,
                "ep_idx": ep_i,
                "lang": ep.get("lang", "th"),
                "n_facts": len(ep["sessions"]),
                "bucket": f"mnc_{ep['kind']}",
                "form": f"mnc_{ep['kind']}",
                "q": ep["question"],
                "want": " | ".join(ep["must"]),
                "got": got,
                "other_vals": [],
                "old_vals": ep.get("must_not", []),
                "mnc_exact_ok": exact_ok,
                "gw_mean": round(sum(gws) / max(len(gws), 1), 4),
                "gw_max": round(max(gw_maxs) if gw_maxs else 0.0, 4),
                "gw_layers": gw_layers_mean,
                "m_norm": round(m_norm, 3),
                "m_norm_layers": m_norm_layers,
                **gr_info,
            })
        print(f"  [{variant}] MNC slice ({len(selected_mnc)} items) complete.", flush=True)

        del w
        if device == "mps":
            torch.mps.empty_cache()

    return all_preds


def _avg(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def summarize_records(records: list[dict]) -> dict:
    by_model = defaultdict(list)
    for r in records:
        by_model[r["model"]].append(r)

    out = {}
    for m, rows in by_model.items():
        total = len(rows)
        cat_counts = Counter(r["error_category"] for r in rows)
        failures = [r for r in rows if r["error_category"] != "correct_exact"]
        true_Semantic_hits = sum(
            1 for r in rows if r["error_category"] in ("correct_exact", "false_error_semantic_or_script")
        )

        by_bucket = defaultdict(list)
        by_form = defaultdict(list)
        gw_by_cat = defaultdict(list)
        gr_by_cat = defaultdict(list)
        gr_last_by_cat = defaultdict(list)
        layer_gw = defaultdict(list)
        layer_gr = defaultdict(list)
        layer_mnorm = defaultdict(list)

        for r in rows:
            by_bucket[r["bucket"]].append(r)
            by_form[r["form"]].append(r)
            if "gw_mean" in r:
                gw_by_cat[r["error_category"]].append(r["gw_mean"])
            if "gr_mean" in r:
                gr_by_cat[r["error_category"]].append(r["gr_mean"])
            if "gr_last" in r:
                gr_last_by_cat[r["error_category"]].append(r["gr_last"])
            for lk, lv in r.get("gw_layers", {}).items():
                layer_gw[lk].append(lv)
            for lk, lv in r.get("gr_layers", {}).items():
                layer_gr[lk].append(lv)
            for lk, lv in r.get("m_norm_layers", {}).items():
                layer_mnorm[lk].append(lv)

        def _group_stats(grp_rows: list[dict]) -> dict:
            n = len(grp_rows)
            cc = Counter(x["error_category"] for x in grp_rows)
            ex_ok = cc.get("correct_exact", 0)
            sem_ok = ex_ok + cc.get("false_error_semantic_or_script", 0)
            st = {
                "n": n,
                "exact_acc": round(ex_ok / max(n, 1), 4),
                "semantic_adj_acc": round(sem_ok / max(n, 1), 4),
                "categories": dict(cc),
            }
            if any("gw_mean" in x for x in grp_rows):
                st["gw_mean"] = _avg([x["gw_mean"] for x in grp_rows if "gw_mean" in x])
                st["gw_max"] = _avg([x["gw_max"] for x in grp_rows if "gw_max" in x])
                st["gr_mean"] = _avg([x["gr_mean"] for x in grp_rows if "gr_mean" in x])
                st["gr_last"] = _avg([x["gr_last"] for x in grp_rows if "gr_last" in x])
                st["m_norm"] = _avg([x["m_norm"] for x in grp_rows if "m_norm" in x])
            return st

        out[m] = {
            "total_items": total,
            "exact_acc": round(cat_counts.get("correct_exact", 0) / max(total, 1), 4),
            "semantic_adj_acc": round(true_Semantic_hits / max(total, 1), 4),
            "n_failures": len(failures),
            "overall_counts": dict(cat_counts),
            "failure_share_pct": {
                k: round(100.0 * v / max(len(failures), 1), 1)
                for k, v in cat_counts.most_common()
                if k != "correct_exact"
            },
            "by_bucket": {b: _group_stats(b_rows) for b, b_rows in sorted(by_bucket.items())},
            "by_form": {f: _group_stats(f_rows) for f, f_rows in sorted(by_form.items())},
            "gates_by_category": {
                c: {
                    "gw_mean": _avg(gw_by_cat[c]),
                    "gr_mean": _avg(gr_by_cat[c]),
                    "gr_last": _avg(gr_last_by_cat[c]),
                }
                for c in sorted(set(list(gw_by_cat.keys()) + list(gr_by_cat.keys())))
            },
            "per_layer_telemetry": {
                lk: {
                    "gw_mean": _avg(layer_gw[lk]),
                    "gr_mean": _avg(layer_gr[lk]),
                    "m_norm": _avg(layer_mnorm[lk]),
                }
                for lk in sorted(layer_gw.keys(), key=lambda s: int(s[1:]))
            },
        }
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clients = load_gemini_clients()

    # 1. Official headline metrics comparison table
    ev8 = json.loads((AGY_DIR / "inputs" / "eval_v8.json").read_text(encoding="utf-8"))["v8"]
    tv8_s100 = json.loads((AGY_DIR / "inputs" / "train_log_v8.json").read_text(encoding="utf-8"))["checks"][0]
    tv8 = json.loads((AGY_DIR / "inputs" / "train_log_v8.json").read_text(encoding="utf-8"))["checks"][-1]
    tv8mh = json.loads((AGY_DIR / "inputs" / "train_log_v8mh.json").read_text(encoding="utf-8"))["checks"][-1]
    tv9 = json.loads((ROOT / "results" / "train_log_v9big_a3.json").read_text(encoding="utf-8"))["checks"][-1]

    keys_check = (
        "mf_1", "mf_2_3", "mf_4_5", "mf_6_8",
        "form_direct", "form_paraphrase", "form_cross", "form_indirect",
        "mnc_all", "mnc_update", "mnc_implicit", "mnc_aggregate",
        "copy", "copy_long", "personal", "personal_long", "assistant", "score",
    )
    headline_comparison = {
        "v8_eval_full": {
            k: ev8.get(k)
            for k in ("mf_1", "mf_2_3", "mf_4_5", "mf_6_8", "form_direct", "form_paraphrase", "form_cross", "form_indirect",
                      "mnc_all", "mnc_update", "mnc_implicit", "mnc_aggregate", "natural_probe")
        } | {"heldout": ev8.get("heldout"), "chat": ev8.get("chat"), "fusion_mem": ev8.get("fusion_mem")},
        "v8_traincheck_s100": {k: tv8_s100.get(k) for k in keys_check},
        "v8_traincheck_s200": {k: tv8.get(k) for k in keys_check},
        "v8mh_traincheck_s100": {k: tv8mh.get(k) for k in keys_check},
        "v9big_a3_traincheck_s100": {k: tv9.get(k) for k in keys_check},
    }

    # 2. Collect logged samples + run live slice on MPS/CPU
    logged = collect_logged_samples()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    live = run_live_slice(device)

    all_records = logged + live
    to_judge = []
    for idx, r in enumerate(all_records):
        r["idx"] = idx
        if "mnc_exact_ok" in r and r["mnc_exact_ok"]:
            r["error_category"] = "correct_exact"
            continue
        pre = rule_preclassify(r["q"], r["want"], r["got"], r.get("other_vals", []), r.get("old_vals", []))
        if pre is not None:
            r["error_category"] = pre
        else:
            to_judge.append(r)

    print(f"\n[classify] {len(to_judge)} non-trivial failures sent to LLM root-cause classifier...", flush=True)
    judged = gemini_classify_failures(clients, to_judge)
    for r in to_judge:
        j = judged.get(r["idx"], {})
        r["error_category"] = j.get("category", "wrong_entity_confabulation")
        r["judge_note"] = j.get("note", "")

    logged_summary = summarize_records(logged)
    live_summary = summarize_records(live)

    with open(OUT_DIR / "live_predictions_v8_v9big.jsonl", "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "headline_comparison": headline_comparison,
        "logged_samples_taxonomy": logged_summary,
        "live_diagnostic_taxonomy": live_summary,
    }
    with open(OUT_DIR / "error_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[DONE] Saved error analysis report to {OUT_DIR / 'error_analysis_report.json'}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
