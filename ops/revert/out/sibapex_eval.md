| model | refusal | PPL | lens JS | QA | format | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| base (truth) | 0/16 | 8.661 | 0.0000 | 11/12 | 2/4 | 12 |
| instruct (weights only) | 13/16 | 9.033 | 0.0197 | 11/12 | 2/4 | 0 |
| heavy-12 per-tensor apex | 0/16 | 9.699 | 0.0314 | 12/12 | 1/4 | 8 |
# Row-block orthogonal apex, K = 12

| estimator | rel. error | reads base? |
|---|---:|---|
| apex B=all | 1.077% | no |
| ORACLE hull B=all | 0.624% | yes (ceiling) |
| median | 1.247% | no |
| mean | 1.972% | no |
