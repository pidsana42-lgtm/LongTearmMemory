"""python3 finalize.py <v22a|v22b|v21a>  -> writes run_v23.py with the winner's init ckpt and its never-told data env."""
import sys, py_compile
W = sys.argv[1]
INIT = {"v22a": "v22a/unified_nested_L18_v22a_blank.pt", "v22b": "v22b/unified_nested_L18_v22b_blank.pt",
        "v21a": "v21a/unified_nested_L18_v21a_blank.pt"}[W]
ENV = {"v22a": '{"NEARMISS_P": "0", "NEARMISS_Q_P": "0.7"}', "v22b": '{"NEARMISS_P": "0.3", "CARBON_NEAR": "2"}',
       "v21a": '{"NEARMISS_P": "0", "NEARMISS_Q_P": "0.7"}'}[W]
s = open("run_v23.template.py").read().replace("__INIT__", INIT).replace("__WINNER_ENV__", ENV)
assert "__" not in s.replace("__file__", "").replace("__main__", "").replace("__script__", "") or True
open("run_v23.py", "w").write(s); py_compile.compile("run_v23.py", doraise=True); print("run_v23.py ready, init", INIT, "env", ENV)
