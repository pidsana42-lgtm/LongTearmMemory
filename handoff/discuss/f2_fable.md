# f2 — binding: mechanism, probe, fixes (Fable)

## 0. First, the metric is weaker than the conclusion drawn from it
In the rows, `spec` ranges from −4.4 to +6.0 (e.g. `ChickenRice ML` vs `30,000 บาท` +5.7; `สิบเก้าพัน` vs a garbled string −4.4). The medians are −.09 (v26a) and +.10 (v21a). With n=74 and SD ≈ 2.5, the standard error is about .3, so v26a's −.23 is not distinguishable from 0. The split subgroups (n=11-29) are noisier still.

Two further problems:
- `spec` does not track behaviour. For v21a, *hits* have spec −1.2 while refusals have +.69. For v26a it is the other way round.
- A difference of mean log-probs is not scale-invariant. A type-mismatched "other" value (a date asked as a name) starts near the floor under empty memory, so the same copy boost lifts it more in log space. That alone can produce negative spec for different-message pairs.

"Bag-of-values" is still the most likely story, because mem_gain is about +2.5 and similar for every told value. Before building on it, switch to a **rank metric** (§2).

## 1. Likely mechanisms, ranked by how directly the code implies them
1. **Query and key live in different spaces.**
   - The written key is `_feat(x_{t-1} + W_k22(pool of L21 over t-23..t), query=False)` (nested_memory.py:402-415).
   - The read query is `_feat(x_t, query=True)` from L18 alone (l.678). At read time the question has no deep L21 context, because L21 is computed after L18.
   - The key is dominated by the *message's* 24-token deep context, the query by the question's L18 state. The two match on topic or style at best. That gives every written key a similar small coefficient: a bag.
2. **The alignment loss trains the wrong read path.**
   - CTX_KALIGN (train_v4.py:676-689) aligns the *raw cosine* `K@qv`, but the read is the ridge `B(G+λI)⁻¹q` (l.308-313). Whitening by (G+λI)⁻¹ shrinks exactly the directions that many writes share, so aligning the cosine does not align the ridge coefficient.
   - It is L18 only, and its query sits at the answer-prefix token (`a0+vpos-1`). That position copies the statement's wording, not the question's.
   - Its negatives are mostly function-word keys, which are easy. The few hard negatives (the keys before other facts' values) barely count.
   - Its positives are any token equal to the value's first id.
3. **Ridge read with collinear keys explains the sign split.**
   - Every position writes, and the 24-token pool makes keys within one message nearly collinear. So G's top eigendirections are roughly one direction per message, and (G+λI)⁻¹ (λ=1) down-weights messages with high write energy.
   - A long, heavily written gold message is penalised relative to a short other message, which can make different-message spec negative.
   - Values in the same message share that direction and are separated only by the residual part, which fits a positive same-message spec.
4. **Slot consolidation merges facts.**
   - `_consolidate_own` (l.615-660) sends each buffered cue to an expert by router argmax and then to a slot by argmax similarity to fixed slot keys.
   - It stores `v_sum/w_sum`, a weighted **average** of every cue that lands in the same slot. Cues from one chat are similar, so collisions are likely, and an averaged slot is a bag of values.
   - The replay query `_feat(bx, query=True)` with `SEM_BX=x` reads M with raw x, while M was written with `x + W_k22(pool)` keys: the same mismatch as #1.
   - After `_fade` over the final gap, the slots carry most of the answer.
5. **The value pool (t..t+5)** is the least likely: a forward pool within one value span does not mix facts.

## 2. Zero-training probe (one script, about 20 min on an L4)
Use the existing `FAST_PROBE` hook (l.429), which stores (k, v, w) for every write. On the 80 told items, at the decision position (the last prompt token) and at the answer-prefix value position, compute these for every layer:
- **(a) Exact per-write attribution.** The RLS read is linear in the writes, so each write's coefficient is `c_j = w_j · k_jᵀ(G+λI)⁻¹q`. Sum it over the gold value's preceding-key positions and over each other fact's positions. Report the rank of gold among the facts, and do the same with raw cosine `q·k_j`.
- **(b) Statement as query.** Feed the gold statement's prefix up to the value (e.g. "my cat's name is") as the query, and rank as in (a).
- **(c) Path split.** Run with `SLOT_OFF=1` (l.854) and with y_fast zeroed (monkeypatch in the script). For each path, compute the **rank metric**: P(gold) among all told values with memory, minus the same with empty memory, using the sum log-prob of each candidate.
- **(d) Slot purity.** In `_consolidate_own`, log `flat` per cue, then count the distinct facts per slot written, and whether the top-weighted slot at read time holds gold.

| Observation | Mechanism |
|---|---|
| Cosine rank is poor in (a) but good in (b) | #1, query/key space (questions don't address statements) |
| Cosine rank is good but ridge-coefficient rank is poor | #3, whitening/collinearity |
| The slot-only rank is about 0 while the M-only rank is above 0, and purity is over 1.5 facts per slot | #4 |
| (a) is good but the rank metric is still about 0 | value/readout (#5, or fast_out) |

Also tag pairs where gold and the other value share a type (two names, two dates). If hits concentrate where gold is the only value of its type, the current hits come from bag + type prior, not binding.

## 3. Fixes, ranked (all fixed-size, in-layer, learned)
**F1. Fix the alignment loss (rework CTX_KALIGN): InfoNCE on the ridge coefficient, all three layers, hard negatives.**
- Logits are `c_j` from §2a, aggregated per *fact*.
- The query is taken at both the decision position and the answer-prefix value position.
- The negatives are the other facts of the same episode (the hard set), plus near-miss value-removed twins (reuse PREF_TWIN's rebuild).
- Apply the same loss to the slot read weights (the slot that holds gold).
- Confirms: the gold coefficient rank rises from about chance to top-1 in over 70% of items within 50 steps, the rank metric goes above 0, leak_told falls, and told recall rises without a refusal change.
- Kills: the rank rises but recall does not (the readout is the bottleneck).

**F2. Make the key and query symmetric.**
- Drop the L21 pool from the key, or make the key a learned pool over the *relation span* in **L18 x** with the shared projection that the question query also uses. The question side then gets the same pool over its own span.
- Keep the deep L21 state only on the value side, where it helps the readout.
- Confirms: (b) and (a) converge, and the cosine gap between gold and other at step 0 after re-init is already above 0.
- Kills: the gap stays at 0, which means questions and statements need a learned map (then use F1).

**F3. Delta-rule or erase-before-write, for M and for slots.**
- For M: `B += w(v − B(G+λI)⁻¹k)kᵀ`, so collinear keys overwrite instead of piling up.
- For slots: one cue per fact (the value-preceding positions, chosen by the write gate) and a delta update `V += rate·(target − V)` per cue, not the batch average. Optionally use stricter routing (top-1 expert at write).
- Confirms: slot purity goes to about 1, and the slot-only rank metric goes above 0.
- Run it only if (d) shows merging.

Order: run the probe, then F1 (cheapest and closest to existing code). Add F3 if (d) shows merging, and F2 if (b) shows the space mismatch.

## 4. PREF_TWIN now?
Wait. With unaddressed reads, the told twin rewards emitting a value, and memory raises every told value, so it trades refusal for leak_told. The never twin has the write detached, so it cannot fix the keys.

Keep the code and reuse its value-removed rebuild as the hard-negative source for F1. Resume PREF_TWIN once the rank metric is above 0 (gold above the other told values in over 60% of items).
