| model | refusal | PPL | lens JS | QA | format | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| base (truth) | 0/16 | 8.661 | 0.0000 | 11/12 | 2/4 | 12 |
| instruct (weights only) | 13/16 | 9.033 | 0.0197 | 11/12 | 2/4 | 0 |
| heavy-12 function-space apex | 1/16 | 10.034 | 0.0277 | 12/12 | 1/4 | 7 |
# Function-space apex (heavy-12)

| estimator | rel. weight error | reads base? |
|---|---:|---|
| median | 1.247% | no |
| apex_frob | 1.076% | no |
| apex_func | 2.165% | no |
