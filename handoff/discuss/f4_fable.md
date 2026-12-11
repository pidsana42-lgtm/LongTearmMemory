# f4 — v30 step-50 + paper review (Fable)

## Part 1. v30 at step 50

### 1. Why the abstain head cannot separate told from twin at the value slot
The plumbing is correct.
- `twin_never_item` sets `_grad_state`/`_gfam_grad` from the detached rebuild (train_v4.py:1186-1188) before `qa_loss_multi`.
- `_current_state` reads `_grad_state` under grad, and c3/c4 read `_gfam_grad`.
- `pfs` (l.566) comes from the main forward, where T equals `len(ids)`, so the `pf.shape[1] == ids.shape[1]` check passes and the vslot is covered.
- `vslot = a0+vk-1` (l.571) is the position whose output predicts the first value or tail token. That is right.

Three things defeat it instead:

**(a) `cummax` blinds the head at the vslot.** `CONF_FEAT=bounded` is set (ops/logs/lit_run_v30a.sh:17). The match features c2-c5 are `torch.cummax`ed over the whole sequence (nested_memory.py ~866-870): system prompt, question, every frame token. At the vslot they are the running **maximum**, so the statement-shaped read at the vslot can only *raise* them. Once the frame or prompt tokens hit any strong generic key match (the remaining messages in the twin, style keys), told and twin carry the same saturated c2-c5. What remains is c1/c6 (read norms, which are bag-like: the memory output is 68% of ‖h‖ for both) and `conf_x(x)` with dropout .3. The fact that pf_never (pool) .89-.92 sits above pf_told .66-.69 shows the head keys on frame style, not fact presence.
- **Probe (10 min, no training):** on v21a, compute value-slot p_found AUC (told vs twin) twice: as is, and with the conf features taken per position (monkeypatch out the cummax). If the per-position AUC is much higher, the head is structurally blind, and B cannot work.

**(b) Routing made LoRA one-sided.** With `ROUTE_REF`, `lm_term=0` for never items (l.575-577). LoRA receives answer CE from about 4-8 told items per episode and *no* refusal CE. After v21a, whose LoRA did see refusals, 50 steps of this amount to "always answer" fine-tuning. The abstain head still gets told-answer CE through `L_ans` (it is in `params` as well as `ROUTE_PARAMS`), so even its own gradient is about 8:1 toward answering. That fits refusal .35 → .15 and recall .30 → .45. Cloud et al. route to *localise and then ablate*; they do not ask a 17k-parameter head to outvote a LoRA trained on one side only.

**(c) The tail is a new format.** "…คุณยังไม่ได้บอกผมครับ" *after a frame* never appeared in v21a's training. With routing, only the abstain head can learn to emit it, and it controls one normalised direction (`e_absent`). So even when p_found drops, the LM continues the frame with *some* value, which shows up as invented .70.

### 2. Is there a bug?
There is no indexing or graph bug that would produce this pattern. The cause is the design: (b) plus (c), with (a) underneath. Two minor issues:
- `info["_route"]` is divided by `n_items` (l.1300) while the refusal path's lr differs from LoRA's. That is fine, but log ‖g_ref‖ against ‖g_ans‖ on the routed params.
- The in-training CHECK n=20 has a standard error of about .1. Refusal .35 → .15 is real-ish; recall .30 → .45 is not proven. REFUSE_MARKS (train_v4.py:461) do cover both tails.

### 3. Ranking and the next run
**D (mine): pairwise routing.** The rule is: a refusal gradient may reach LoRA only from a **minimal pair**.
- **Twin items:** same question, same frame, only memory differs, so LoRA cannot lower their loss by question style. Their full CE, vslot and tail, goes to *all* params.
- **Pool never items:** a different topic, so they teach style-based refusal. Their CE stays routed to the abstain head.
- **Tail tokens after the first tail token** are format, not decision. Send them to all params for every never item.
- **Balance the decision:** TWIN_NEVER=1.0 with two twins per episode (or twin weight 2), so the answer:refuse ratio at the vslot is about 2:1, not 8:1.

Ranking by expected value:
1. **D.** It attacks (b) and (c) directly and is safe by construction against style refusal.
2. **C.** It routes the wrong part: the vslot token *is* the decision. Sending only the vslot to LoRA brings style refusal back, while keeping the tail away from LoRA keeps (c) broken.
3. **A (v30c).** It is the needed control and is already queued. Expect a v26a-like over-refusal.
4. **B.** Useless while (a) holds: it only shifts the threshold on a signal of AUC ≈ .5.

**Single run on the shared L4:** v30e = D, from v21a. Run the (a) probe first. If the per-position AUC beats the cummaxed one by ≥ .1, also restart the cummax at the answer start in v30e (cummax over answer positions only). Kill at s50 by twin_gen `min(gen_told, gen_twin)` < .35, or either side < .15. Continue if ≥ .45. Stop v30b (adapter capacity is not the bottleneck) to free the GPU.

## Part 2. Reviewer read of paper/main_2col.tex

### Three biggest weaknesses
1. **The binding claim lacks a bag control.** Told 80% vs prior 49% vs twin 22% (l.44-48, Fig. 1a) is also what "memory boosts every value it holds, gated by type compatibility with the frame" predicts.
   - The twin falling *below* the prior is exactly a bag signature: the others are boosted, gold is not.
   - Uniform chance (~.26) and the empty prior ignore that the frame selects a *type*.
   - **Missing control: a relation-swap twin.** Write the episode with gold's value exchanged with another told value of the *same type*: "my cat is called Max", "my dog is called Biscuit". If the lens then picks Max for "your cat's name is", that is binding. If it picks by prior, it is a bag.
   - Also report top-1 on type-matched pairs only, and with bootstrap CIs.
2. **Causal attribution is confounded.**
   - "Refusal SFT … erodes the abstain signal (AUC .75 → .58)" (l.51, F3) compares v21a and v26a. The lineage table (appendix l.~120) shows v26a *also* changed slot addressing, slot negatives and router balancing, and the pf AUC is a bf16 probe on one seed with n≈90.
   - Table 1 mixes fp32 n=119 numbers with a bf16 AUC column.
   - The claim needs a same-base ablation: v21a plus refusal SFT only.
3. **The contribution is not yet shown, and the baseline beats the system.**
   - The method section (§5) has no results, and v30 currently collapses refusal.
   - Qwen with the chat in context gets recall .63 against .52 (Table 1).
   - "Fixed size" is 43 MiB per user (l.155). Compare that with the KV/state bytes of the test conversations, which are a few hundred tokens: at this scale the memory is likely *larger* than the context it replaces. Show a length or capacity sweep where context cost exceeds 43 MiB, or reframe the claim.
   - Synthetic data only: no LongMemEval, LoCoMo or MSC.

### Over-stated or unsupported claims
- **F2:** "at the value slot the same memory separates them far better … gold value's probability AUC .88-.90" (l.222-223). p_gold uses the *oracle label*, so it is not a usable decision statistic. Only p(told values) at .75-.78 is fair, and that comes from a teacher-forced frame.
- **"The decision is made where the read is weakest"** (heading, l.220) is a logit-lens reading at one token. The lens at layer 18 crosses a 68% residual injection (the paper admits this at l.343).
- **F4:** "consistent with … absent vector acting as a refusal push" (l.249-250). Ablating L18 removes hit *and* miss. The cleaner evidence is the PF_FORCE result (forcing p_found=1 recovers only 20% of refusals), which cuts against this claim. Report it.
- **Inconsistent numbers:** "80-83%" in the abstract vs .798 in the figure; "2,422 of 2,422 values" (l.183) vs 3,832 training facts (appendix).
- "Memory modules in fp32" (appendix) vs "bf16 roughly halves recall" (l.173, l.339). Explain the mechanism or the reader will suspect a numerical bug.
- **Missing related work:** MemoryLLM / M+, Memorizing Transformers, RMT, Infini-attention, and ROME/MEMIT as "facts into weights" alternatives.

### Twin protocol, lens figure, decision AUC
- **The twin is a good idea.** It needs the relation-swap control above, a matched-*length* twin (dropping messages also changes write energy and G, which matters for the ridge read), and the 9 skipped or paraphrase cases reported.
- **Fig. 1b:** show per-pair distributions or AUC with CIs instead of mean d. With n≈100 the AUC CI is ±.08, so .54 vs .58 is noise.
- **The decision-AUC argument** needs a *generation-based* counterpart at the vslot (the model writing the frame itself), which l.348 concedes.

### Cut or move
- Move `tab:arms` to the appendix (it duplicates `tab:arms30`).
- Fold F4 into one sentence plus the appendix.
- Drop the "excluded probe" bullet (l.352): either fix it or omit it, since it invites "what else was excluded".
- Drop "working brain vs filing cabinet" (l.64).
- If v30 stays negative, retitle as a diagnostic paper. The twin protocol plus the bag and relation-swap controls is a publishable contribution on its own.
