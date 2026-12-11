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
| apex_tensor | 31.860% | no |
| apex_tensor_ridge0.1 | 1.336% | no |
| apex_tensor_ridge1 | 1.378% | no |
| apex_tensor_ridge10 | 1.380% | no |
| wmedian_apex | 1.561% | no |
| oracle_hull_global | 1.297% | yes (ceiling) |
| oracle_hull_tensor | 0.624% | yes (ceiling) |
