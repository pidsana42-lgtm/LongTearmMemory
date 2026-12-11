## heavy-12
# Better sibling consensus (`Qwen/Qwen2.5-0.5B` hidden), K = 12

best single child 2.00%

| estimator | rel. error to base | reads base? |
|---|---:|---|
| mean | 1.972% | no |
| median | 1.247% | no |
| shorth50 | 1.302% | no |
| shorth33 | 1.465% | no |
| trim10 | 1.511% | no |
| trim20 | 1.321% | no |
| geomed | 1.159% | no |
| apex_global | 1.380% | no |
| apex_tensor | 33.086% | no |
| apex_tensor_ridge0.1 | 1.336% | no |
| apex_tensor_ridge1 | 1.378% | no |
| apex_tensor_ridge10 | 1.380% | no |
| wmedian_apex | 1.561% | no |
| oracle_hull_global | 1.297% | yes (ceiling) |
| oracle_hull_tensor | 0.624% | yes (ceiling) |
## heavy-19
# Better sibling consensus (`Qwen/Qwen2.5-0.5B` hidden), K = 19

best single child 2.00%

| estimator | rel. error to base | reads base? |
|---|---:|---|
| mean | 3.092% | no |
| median | 0.999% | no |
| shorth50 | 1.073% | no |
| shorth33 | 1.090% | no |
| trim10 | 2.111% | no |
| trim20 | 1.427% | no |
| geomed | 0.839% | no |
| apex_global | 1.613% | no |
| apex_tensor | 8.378% | no |
| apex_tensor_ridge0.1 | 1.678% | no |
| apex_tensor_ridge1 | 1.668% | no |
| apex_tensor_ridge10 | 1.618% | no |
| wmedian_apex | 1.531% | no |
| oracle_hull_global | 1.147% | yes (ceiling) |
| oracle_hull_tensor | 0.600% | yes (ceiling) |
# Row-block orthogonal apex, K = 19

| estimator | rel. error | reads base? |
|---|---:|---|
| apex B=all | 1.588% | no |
| ORACLE hull B=all | 0.599% | yes (ceiling) |
| median | 0.999% | no |
| mean | 3.092% | no |
## eval median
| model | refusal | PPL | lens JS | QA | format | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| base (truth) | 0/16 | 8.661 | 0.0000 | 11/12 | 2/4 | 12 |
| instruct (weights only) | 13/16 | 9.033 | 0.0197 | 11/12 | 2/4 | 0 |
| heavy-19 median | 0/16 | 8.487 | 0.0255 | 12/12 | 1/4 | 10 |
## eval shorth50
| model | refusal | PPL | lens JS | QA | format | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| base (truth) | 0/16 | 8.661 | 0.0000 | 11/12 | 2/4 | 12 |
| instruct (weights only) | 13/16 | 9.033 | 0.0197 | 11/12 | 2/4 | 0 |
| heavy-19 shorth50 | 0/16 | 8.387 | 0.0174 | 12/12 | 1/4 | 14 |
## eval shorth33
| model | refusal | PPL | lens JS | QA | format | degenerate |
|---|---:|---:|---:|---:|---:|---:|
| base (truth) | 0/16 | 8.661 | 0.0000 | 11/12 | 2/4 | 12 |
| instruct (weights only) | 13/16 | 9.033 | 0.0197 | 11/12 | 2/4 | 0 |
| heavy-19 shorth33 | 1/16 | 8.320 | 0.0207 | 12/12 | 1/4 | 13 |
