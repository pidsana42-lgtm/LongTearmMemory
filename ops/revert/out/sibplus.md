# Better sibling consensus (`Qwen/Qwen2.5-0.5B` hidden), K = 12

best single child 2.00%

| estimator | rel. error to base | reads base? |
|---|---:|---|
| mean | 1.972% | no |
| median | 1.247% | no |
| trim10 | 1.511% | no |
| trim20 | 1.321% | no |
| geomed | 1.159% | no |
| apex_global | 1.380% | no |
| apex_tensor | 26.431% | no |
| wmedian_apex | 1.561% | no |
| oracle_hull_global | 1.297% | yes (ceiling) |
| oracle_hull_tensor | 0.624% | yes (ceiling) |

# Better sibling consensus (`Qwen/Qwen2.5-0.5B` hidden), K = 26

best single child 0.08%

| estimator | rel. error to base | reads base? |
|---|---:|---|
| mean | 0.972% | no |
| median | 0.147% | no |
| trim10 | 0.584% | no |
| trim20 | 0.351% | no |
| geomed | 0.110% | no |
| apex_global | 0.459% | no |
| apex_tensor | 158.749% | no |
| wmedian_apex | 0.079% | no |
| oracle_hull_global | 0.051% | yes (ceiling) |
| oracle_hull_tensor | 0.075% | yes (ceiling) |

## eval median
| model | refusal | PPL | lens JS | QA | format | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| base (truth) | 0/16 | 8.661 | 0.0000 | 11/12 | 2/4 | 12 |
| instruct (weights only) | 13/16 | 9.033 | 0.0197 | 11/12 | 2/4 | 0 |
| heavy-12 median | 0/16 | 8.625 | 0.0298 | 12/12 | 1/4 | 13 |

## eval trim20
| model | refusal | PPL | lens JS | QA | format | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| base (truth) | 0/16 | 8.661 | 0.0000 | 11/12 | 2/4 | 12 |
| instruct (weights only) | 13/16 | 9.033 | 0.0197 | 11/12 | 2/4 | 0 |
| heavy-12 trim20 | 0/16 | 9.011 | 0.0313 | 12/12 | 1/4 | 12 |

## eval geomed
| model | refusal | PPL | lens JS | QA | format | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| base (truth) | 0/16 | 8.661 | 0.0000 | 11/12 | 2/4 | 12 |
| instruct (weights only) | 13/16 | 9.033 | 0.0197 | 11/12 | 2/4 | 0 |
| heavy-12 geomed | 0/16 | 10.189 | 0.0361 | 12/12 | 1/4 | 13 |

## eval apex_tensor
| model | refusal | PPL | lens JS | QA | format | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| base (truth) | 0/16 | 8.661 | 0.0000 | 11/12 | 2/4 | 12 |
| instruct (weights only) | 13/16 | 9.033 | 0.0197 | 11/12 | 2/4 | 0 |
| heavy-12 apex_tensor | 0/16 | 2956995.950 | 0.6666 | 0/12 | 0/4 | 8 |

## eval wmedian_apex
| model | refusal | PPL | lens JS | QA | format | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| base (truth) | 0/16 | 8.661 | 0.0000 | 11/12 | 2/4 | 12 |
| instruct (weights only) | 13/16 | 9.033 | 0.0197 | 11/12 | 2/4 | 0 |
| heavy-12 wmedian_apex | 1/16 | 8.889 | 0.0378 | 12/12 | 1/4 | 3 |
