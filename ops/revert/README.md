# Track 2: Undoing post-training / finding a hidden base

**Goal:** recover a hidden base model (weights or output distribution) from public releases only: instruct models, fine-tunes, siblings, and generic text.

**Rules used throughout:**
- the base weights are never read to build an estimate; they are used only to score
- no continued pre-training (CPT)
- no training-based reversion

## Notes

| File | What it is |
|---|---|
| `REPORT_TH.md` | Full experiment log in Thai, §6.x = one experiment each |
| `ALGORITHMS_TH.md`, `RELATED_WORK_TH.md`, `HELDOUT_PREREG.md` | Method notes, related work, pre-registration of the held-out test |
| `figures/` | Figures produced by `make_figures.py` |
| `out/` | Per-experiment result JSON / Markdown (large `.pt` / `.npz` excluded) |

## Scripts by topic

**Weight-space reversion (Track 2, part A)**
- `revert_exact.py`: lossless fp32 delta
- `export_delta.py`, `apply_delta.py`: portable 2-bit sign + magnitude Δ artifact
- `revert_estimators.py`, `revert_rank.py`: estimators and low-rank reversion
- `delta_*.py`: anatomy of Δ = θ_post − θ_base
- `sign_prior.py`, `sign_transfer.py`: predicting sign(Δ) from θ_post

**Behavioural restoration (Track 2, part A)**
- `abliterate.py`, `steer_probe.py`, `multiaxis.py`: single- and multi-axis steering
- `capability_probe.py`, `prompt_mode_probe.py`, `logit_lens_probe.py`

**Hidden base from siblings (Track 2, part B)**
- `sibling_restore.py`, `sibling_plus.py`, `sibling_func.py`, `sibling_rows.py`, `sibling_eval.py`: median of many full fine-tunes
- `hf_screen.py`, `official_pick.py`, `lineage_audit.py`, `kimi_lineage_probe.py`: finding candidates and checking lineage
- `apex_restore.py`, `apex_lab*.py`: orthogonal-apex estimate from sibling Gram matrices
- `mother_compare.py`, `nj_d2.py`: root finding (right-angle test vs MoTHer, neighbour joining on D²)
- `heldout_build.py`, `heldout_probe.py`: pre-registered held-out evaluation

**Family-free distribution recovery (Track 2, part B)**
- `family_free.py`, `family_free2.py`: instruct model plus generic text only
- `proxy_gamma.py`, `proxy_grid.py`, `proxy_logits*.py`: base-free choice of mixing weight and temperature

**Later probes**
- `moe_probe.py`: untouched MoE experts (none found)
- `grad_probe.py`, `adam_probe.py`, `loss_grad_probe.py`: does the pre-training gradient point to the base? (no)
- `emb_probe.py`, `bitagree_probe.py`: untied embedding rows that survive post-training; sibling bit-agreement
- `newton_probe.py`: Newton-step premise (fails)
- `damp_probe.py`: late-layer residual damping (negative)
- `tok_reset_probe.py`: resetting chat-template special-token rows (positive, −22% chat KL on Qwen3-1.7B, n=12)

**Excluded by the rules (they train), kept for reference:** `cpt_restore.py` (raw-text CPT), `policy_extrapolate.py` (trains a LoRA).

**Infrastructure:** `modal_jobs.py`, `modal_probes.py`, `*_job.sh`, `make_figures.py`, `cite.py`.

## Running

Most probes run on a free Colab CPU (12 GB RAM). They stream only the tensors they need from Hugging Face by HTTP range reads of the safetensors files (`heldout_build.py`). Example:

```bash
python emb_probe.py --base Qwen/Qwen2.5-7B --post Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-Coder-7B --out out/emb_q25_7b
```
