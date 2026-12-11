# f1 — second opinion on recall diagnosis + PREF_TWIN / v29a (Fable)

## 0. Likely crash in v29a — check now
`pref_twin_loss` calls `w.memory.reset_memory()` (train_v4.py:1074). That runs `G_rls.zero_()` **in place** (nested_memory.py ~507; peers too). But the first sem write of the episode in `run_multi` took `G = self.G_rls` **without clone** (nested_memory.py:432). `G * keep.mean()` (l.435) saves G for backward, because `keep` needs grad through LoRA(L6+) → x → gate_forget. So `loss.backward()` at train_v4.py:1425 should raise the "modified by an inplace operation" error. The except branch at l.1432 re-raises anything that is not OOM. I reproduced the pattern with a 3x3 toy. If the s25 log never appears, this is why. Fix: replace the reset at l.1074 with `m.__dict__.update(_grad_state=None, _gfam_grad=None, _pending=None, _conf_peak=None, _sc_cache=None)` for each mem, so nothing changes in place (buffers are still zero from the reset at l.1094), and also clone at l.432 the same way l.694 already does.

## 1. Is the diagnosis sound?
Mostly yes: memory carries value-specific evidence, and the failure is in the decision to answer. Remaining confounds:
- **PF_FORCE is not L18-only.** `MEM_ABSTAIN` is read by every NestedMemory (nested_memory.py:213) and `PF_FORCE` is read inside each forward (l.880), so L12 and L22 were forced too. The 20% recovery is therefore an all-layer, all-token intervention. Setting pf=1 on the system-prompt and question tokens, where pf is normally low, puts the input far from training, so 20% is a lower bound. It does not prove "the refusal lives in LoRA".
- **Bare-value teacher forcing** measures relative evidence (+2.6 nats/token), not whether the value wins the decision. The gold value can be +2.6 nats above baseline and still sit far below the refusal's first token. What matters is the log-odds at the first answer token.
- **Probe sampling.** `_episode([a_sc])` with `qa[0]` always (recall_diag.py:74) means one scenario, always the first fact. That differs from the multi-fact never_told eval (position/fade bias).
- **bf16 vs fp32.** Recall halves (.29 → .13) on precision alone, so the decision is on a knife edge. The RLS familiarity `c3 = 1 - λ q·Z/|q|²` (l.698) is a difference of near-equal numbers, which loses most of its precision in bf16. Training runs in bf16 and the Mac eval in fp32, so the abstain head is fitted in one numeric regime and scored in another. Keep the memory and abstain path in fp32 for both.

**Single most useful measurement:** a 2x2 of first-token decision log-odds, `ℓ = log P(answer-start) − log P(refusal-start)`, over {told q, near-miss never q (value messages removed)} × {told memory, empty memory}, then the AUC of ℓ between told and never questions.
- AUC ≥ .85 but the threshold is in the wrong place: this is calibration, and preference or bias training will work.
- ℓ on told questions barely changes between told and empty memory (Δ ≈ 0): the decision circuit does not read memory evidence, so no reweighting of losses will help. Fix how that evidence reaches the decision (expt A below).
- AUC ≈ .6: the evidence cannot be separated, so improve familiarity first.

This takes about 20 minutes on existing checkpoints (v21a, v26a) and decides between calibration work and architecture work.

## 2. PREF_TWIN code review
- **In-place reset bug** (see §0). This is the blocker.
- **The never twin backprops through a second write graph** (l.1073-1081). The loss "prefer refusal" can be lowered by making the writes of the *other* facts less informative, which pushes the write path toward amnesia. It also roughly doubles activation memory: OOM gets swallowed at l.1432-1438 and the episode is silently skipped, which biases training toward short episodes. Detach it with `st2 = [tuple(x.detach() for x in s) if s is not None else None for s in st2]` and `sg2 = [g.detach() if g is not None else None for g in sg2]`. Count OOM skips.
- **Label noise in the never twin, which is the dangerous one.** The filter `vl not in m.lower()` (l.1071) removes only literal surface forms. "Max/แม็กซ์", digits vs Thai or English number words, and similar variants leave the fact in memory while the target says "refuse". The check at l.1073 is trivially true after filtering, so it guards nothing. When `v not in a` (case-sensitive at l.1083 versus the lower-case filter, or a paraphrased answer), `rej = a`. That is defensible only if the fact is truly gone. Restrict the never twin to items with `v in a` and ≥ 2 other told values. Better still, verify with plain Qwen given the reduced messages in context that it cannot produce v.
- **Scale.** `PREF_W*lp` is added to an episode *mean* (l.1170-1174). One pref term weighs about as much as all ~9 QA items together, times β=2. From a checkpoint that degrades after 100 steps, that is a large shove. Use PREF_W ≈ .3.
- **Length normalisation hides the decision.** The refusal is deterministic after its first token, so its mean log-prob is roughly `lp(first)/~10`. The margin `d` is dominated by the gold answer's value tokens (told twin) and the swapped value (never twin). The gradient on the decisive first token is diluted about 10x. Score the first 2-3 answer tokens (sum), or add a first-token log-odds term next to SimPO.
- **The told twin has no anchor on the chosen answer** apart from the SFT items. That is fine here, but log mean `s_c` as well as `d`: SimPO can raise the margin by lowering both scores.
- Minor: `_gfam_grad` is not cloned at l.1045 (harmless today). After the twin, the live state is the never-twin state (harmless, because the next episode resets).

## 3. v29a as configured
Not a good run yet: it probably crashes, and if it doesn't, it trains on noisy never twins through the write path. Before relaunching:
1. Fix §0.
2. Detach the never twin.
3. Filter to literal-value items.
4. Use PREF_W .3 and lr 7e-5.
5. Score the decision tokens.
6. Run a full never_told eval at s25 and s50, in the training precision.

Add a second arm: **v29b, init from v21a** (refusal not yet baked in) with CTX_NEVER .3 and the same twins. If the twins teach a memory-conditioned decision, v29b should land near refusal ≥ .6 with recall ≥ .45. v29a can only claw back recall from a model that over-refuses.

## 4. Next experiments (ranked)
**A. Near-miss twin supervision of p_found itself, at all three layers.** BCE on p_found at the question's last token: told twin → 1, value-removed twin → 0. Same question text, so topic familiarity cancels. PF_LOSS used never-questions drawn from *other* scenarios, which is easy topic-mismatch, so p_found learned "is this topic familiar". That explains .49 on told. Then condition the refusal SFT on the twin only.
- Confirms: p_found AUC between told and twin-never goes from roughly .6 to over .85, recall rises without leak rising, and the §1 Δ grows.
- Kills: the AUC stays flat. Then the RLS key space cannot separate "value written" from "topic written", which is a write-key problem (Zoology/MQAR-style).

**B. On-policy preference (Cheng et al. Idk-DPO / KTO) instead of canned refusals.** Sample the model's own answers on told and twin-never questions and label them by string match (hit, refuse, wrong-value). Prefer hit > refuse on told, and refuse > invented on never. Never SFT a canned string.
- Confirms: "invented" falls while recall holds, and the margins transfer to the held-out chat_demo.
- Kills: the model collapses to one mode within 50 steps.

**C. fp32 memory/abstain path plus a decision-token readout.** Keep the RLS solve and the conf features in fp32 under autocast-off. This is a correctness fix more than a knob, and it is a prerequisite for comparing anything between Modal and Mac.
- Confirms: Modal-bf16 and Mac-fp32 recall agree within .03 and the p_found variance on told items shrinks.
- Kills: the gap persists. Then it is a LoRA or LM-numerics issue, not familiarity.
