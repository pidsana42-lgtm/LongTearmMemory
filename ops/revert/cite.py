"""Numbered citations [n] for PAPER_A.md / PAPER_B.md (2026-12-10). Run after polish_B.py.
Every replacement must match exactly once, so a prose change upstream fails loudly here."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NB = " "  # keep "et al. [n]" on one line


def c(*n):
    return NB + "[" + ", ".join(str(x) for x in n) + "]"


A = [
    ("Our companion paper (Thabunsri, 2026b) addresses", "Our companion paper" + c(13) + " addresses"),
    ("Ilharco et al. (ICLR 2023, arXiv:2212.04089) define task vectors",
     "Ilharco et al." + c(1) + " define task vectors"),
    ("requires access to the base model. TaLoS (arXiv:2504.02620) notes",
     "requires access to the base model, as does its tangent-space variant" + c(2) + ". TaLoS" + c(5) + " notes"),
    ("Horwitz et al. (*Spectral DeTuning*, ICML 2024, arXiv:2402.10208) recover",
     "Horwitz et al. (*Spectral DeTuning*)" + c(3) + " recover"),
    ("The companion paper (Thabunsri, 2026b) tackles", "The companion paper" + c(13) + " tackles"),
    ("*DG-Hard / Spectral Unforgetting* (arXiv:2605.20296) assumes", "*DG-Hard / Spectral Unforgetting*" + c(7) + " assumes"),
    ("*BitDelta* (NeurIPS 2024) and *Rank Measures of Fine-Tuning Updates Need a Noise Baseline* (arXiv:2610.22438) show that full fine-tuning yields high-rank or full-rank updates.",
     "*BitDelta*" + c(4) + " and *Rank Measures of Fine-Tuning Updates Need a Noise Baseline*" + c(9)
     + " show that full fine-tuning yields high-rank or full-rank updates, and Shuttleworth et al." + c(6)
     + " find that LoRA and full fine-tuning produce structurally different updates."),
    ("*SFT-Eraser* (arXiv:2605.06632) uses", "*SFT-Eraser*" + c(8) + " uses"),
    ("*Does Fine-Tuning Undo Activation Steering?* (EMNLP 2026) shows", "*Does Fine-Tuning Undo Activation Steering?*" + c(10) + " shows"),
    ("Li et al. (2026, arXiv:2610.05292) ask", "Li et al." + c(12) + " ask"),
    ("follows Arditi et al. (2024).", "follows Arditi et al." + c(11) + "."),
    ("covered in our companion paper (Thabunsri, 2026b).", "covered in our companion paper" + c(13) + "."),
    ("6. *LoRA vs Full Fine-tuning: An Illusion of Equivalence*, NeurIPS 2025.",
     "6. Shuttleworth et al., *\"LoRA vs Full Fine-tuning: An Illusion of Equivalence\"*, NeurIPS 2025 (`arXiv:2410.21228`)."),
]

B = [
    ("dense and high-rank (Thabunsri, 2026a), and fine-tunes", "dense and high-rank" + c(18) + ", and fine-tunes"),
    ("Our companion paper (Thabunsri, 2026a) shows", "Our companion paper" + c(18) + " shows"),
    ("Horwitz et al. (*Spectral DeTuning*, ICML 2024, arXiv:2402.10208) recover",
     "Horwitz et al. (*Spectral DeTuning*)" + c(1) + " recover"),
    ("*DG-Hard / Spectral Unforgetting* (arXiv:2605.20296) assumes", "*DG-Hard / Spectral Unforgetting*" + c(21) + " assumes"),
    ("in our companion paper falsify", "in our companion paper" + c(18) + " falsify"),
    ("Unsupervised MoTHer recovery (Horwitz et al., ICLR 2025, arXiv:2405.18432) builds",
     "Unsupervised MoTHer recovery" + c(12) + " builds"),
    ("(Thakur and Khoury, 2026, arXiv:2608.14929)", c(13).lstrip(NB)),
    ("modelDNA (Adil and Aamir, 2026, arXiv:2607.10617) verify", "modelDNA" + c(14) + " verify"),
    ("Cross-LoRA (Xia et al., 2025, arXiv:2508.05232) transfers", "Cross-LoRA" + c(15) + " transfers"),
    ("HyperRepair (Tang et al., 2026, arXiv:2610.41147) restores", "HyperRepair" + c(16) + " restores"),
    ("Li et al. (2026, arXiv:2610.05292) ask", "Li et al." + c(20) + " ask"),
    ("Proxy-tuning (Liu et al., 2024),", "Proxy-tuning" + c(3) + ","),
    ("(Shihab et al., 2026, arXiv:2606.00400),", c(17).lstrip(NB) + ","),
    ("(Mitchell et al., ICLR 2024) add", c(4).lstrip(NB) + " add"),
    ("Contrastive decoding (Li et al., 2023) and DoLa (Chuang et al., 2024) contrast",
     "Contrastive decoding" + c(5) + " and DoLa" + c(6) + " contrast"),
    ("(Guo et al., 2017; OpenAI, 2023),", c(7, 8).lstrip(NB) + ","),
    ("Model soups (Wortsman et al., 2022) and TIES-merging (Yadav et al., 2023) average",
     "Model soups" + c(9) + " and TIES-merging" + c(10) + " average"),
    ("follows Arditi et al. (2024).", "follows Arditi et al." + c(19) + "."),
    ("covered in our companion paper (Thabunsri, 2026a).", "covered in our companion paper" + c(18) + "."),
    ("MoTHer (Horwitz et al., 2025) recovers", "MoTHer" + c(12) + " recovers"),
    ("already exist (Thabunsri, 2026a), so", "already exist" + c(18) + ", so"),
    ("on WikiText-2 test paragraphs", "on WikiText-2" + c(11) + " test paragraphs"),
    ("Another option is to learn", "BitDelta" + c(2) + " shows that a fine-tuning update survives as its signs plus one scale. Another option is to learn"),
    ("18. Thabunsri, P., *\"When Can Post-Training Be Undone? Dense Deltas, Two-Bit Side Files, and Single-Axis Behavioral Restoration\"*, companion paper, 2026 (2026a).",
     "18. Thabunsri, P., *\"When Can Post-Training Be Undone? Dense Deltas, Two-Bit Side Files, and Single-Axis Behavioral Restoration\"*, companion paper, 2026 (2026a).\n"
     "19. Arditi et al., *\"Refusal in Language Models Is Mediated by a Single Direction\"*, NeurIPS 2024 (`arXiv:2406.11717`).\n"
     "20. Li et al., *\"Erased, Rerouted, or Rescaled? Post-Training and the Causal Quotient of a Language Model's Belief State\"*, 2026 (`arXiv:2610.05292`).\n"
     "21. *DG-Hard / Spectral Unforgetting* (`arXiv:2605.20296`)."),
]

for name, reps in (("PAPER_A.md", A), ("PAPER_B.md", B)):
    p = os.path.join(HERE, name)
    s = open(p, encoding="utf-8").read()
    for old, new in reps:
        k = s.count(old)
        assert k == 1, (name, k, old[:70])
        s = s.replace(old, new)
    open(p, "w", encoding="utf-8").write(s)
    print(name, "citations:", len(reps))
