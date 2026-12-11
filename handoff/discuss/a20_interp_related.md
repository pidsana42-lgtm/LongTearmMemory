# a20 — Interpretability methods & related work for our memory failure (2026-12-04)

Our evidence so far (MORNING_REPORT_TH.md 20:14-21:00): decision AUC told-vs-twin .57-.60; L18 p_found AUC .75 (v21a) → .58 (v26a);
memory output norm L18 68% / L12 47% / L22 13% of h, almost identical told vs twin; readout top1 ~.30 vs chance .23;
behaviour rank top1 .14-.16 < chance .22; ablate L12 → answer less, ablate L18 → answer more.

| Work | Method | Finding | How we use it |
|---|---|---|---|
| Ferrando, Obeso, Rajamanoharan, Nanda — *Do I Know This Entity?* (ICLR 2025) | SAE latents; difference directions; steering | "known vs unknown entity" directions causally drive refusal; chat FT repurposed them; they work by disrupting attention heads that move attributes | **E2**: diff-in-means "fact present" direction (told − twin) per layer at the decision token; check alignment with L18 output and causal effect (diagnostic steering only) |
| Arditi et al. — *Refusal is mediated by a single direction* (NeurIPS 2024) | diff-in-means refusal direction, ablate/add | one direction controls refusal | **E2b**: refusal direction (refuse − answer); cos with L18 `e_absent`/blend; ablate → does recall return? |
| Meng et al. ROME (2022); Sharma, Atkinson, Bau — *Locating & Editing Factual Associations in Mamba* (2024) | activation patching / causal tracing (Mamba = fixed recurrent state, closest to our memory) | localises the states that carry a fact | **E1**: patch each memory layer's output (and state) from the told run into the twin run; answer recovery per layer |
| Geva et al. — *Dissecting Recall of Factual Associations* (EMNLP 2023) | attention knockout | recall = subject enrichment → relation propagation → attribute extraction by attention | our query must carry the RELATION at the read position; test where relation info is present at the decision token |
| Feng & Steinhardt — *How do LMs bind entities in context?* (ICLR 2024) | causal interventions | in-context binding uses additive "binding ID" vectors in a subspace | **E3**: linear probe on WRITE keys: can the key predict the fact's relation (cat-name vs dog-name)? If not, keys carry no binding info → write fix (F2) |
| Wu et al. — *Retrieval Head* (ICLR 2025) | head pruning | <5% heads do copy-retrieval; pruning → hallucination | our memory plays the retrieval-head role; it must be selective |
| Belrose et al. — *Tuned Lens* (2023) | affine per-layer translators | logit lens is brittle in early layers | logit lens OK for L12+; train tuned lens if early layers matter |
| Steering/abstention 2025-26 (MERA; *Decodable but not corrected by steering*) | probes vs steering | probes detect failure better than fixed steering corrects it | use directions as DIAGNOSTICS; the fix must be trained (no hand-coded gate overrides) |

## Proposed zero-training experiments (Modal L4, ~30 min each, v21a + v26a)
- **E1 activation patching** told→twin per memory layer (output and pre-memory residual) → % answer recovery.
- **E2 directions**: fact-present (told−twin) and refusal (refuse−answer) diff-in-means per layer; cos with each memory layer's output; causal ablation.
- **E3 key probe**: logistic probe (relation label) on write keys vs on question queries; cross-decoding key↔query.
