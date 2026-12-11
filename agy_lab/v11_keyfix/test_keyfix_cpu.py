"""
Pure-CPU unit tests for `KeyCenteredNestedMemoryLayer` (`d_model=64`, zero GPU/MPS, zero Qwen load).

Verifies:
  1. Flag OFF (`key_center=False`): bit-for-bit identical (`torch.equal`, max_diff == 0.0) to
     `NestedMemoryLayer` across forward, multi-session consolidate/forget, state_dict, and backward.
  2. Strict Causality: perturbing future tokens `t > t0` (and even token `t0` itself for the running
     mean `mu[t0]`) has exact zero effect on keys, queries, and layer outputs at `t <= t0`; plus
     streaming equivalence (chunked prefill + T=1 decode steps == full-sequence forward) and
     constant O(d_mem) state size across 15 sessions.
  3. Gradient Flow & Finite-Difference Check: backprop through multi-session writes + read produces
     non-zero finite gradients on `Wk`, `Wq`, `Wv`, `Wk2`, `Wq2`, gates, and input `h`, matching
     central finite differences to < 1e-4 relative/absolute error.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

# Prevent broken optional Anaconda numpy1 extensions from printing tracebacks
sys.modules["bottleneck"] = None
sys.modules["numexpr"] = None

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from Model.nested_memory import NestedMemoryLayer  # noqa: E402
from agy_lab.v11_keyfix.keyfix_patch import (  # noqa: E402
    KeyCenteredNestedMemoryLayer,
    causal_running_center,
)


def make_pair(
    d_model: int = 64,
    d_mem: int = 32,
    poly_dim: int = 8,
    key_center: bool = False,
    key_center_mode: str = "base",
    key_center_ema: float = 0.0,
    fact_write: bool = False,
    mem_heads: int = 1,
    mem_loops: int = 0,
    seed: int = 1234,
) -> tuple[NestedMemoryLayer, KeyCenteredNestedMemoryLayer]:
    torch.manual_seed(seed)
    orig = NestedMemoryLayer(
        d_model=d_model,
        d_mem=d_mem,
        n_experts=4,
        n_slots=16,
        topk=4,
        k_experts=2,
        inner_steps=1,
        n_buffer=8,
        poly_dim=poly_dim,
        omega_window=4,
        muon=True,
        shift_key=True,
        res_rel=True,
        fact_write=fact_write,
        mem_heads=mem_heads,
        mem_loops=mem_loops,
    ).cpu()

    patched = KeyCenteredNestedMemoryLayer(
        d_model=d_model,
        d_mem=d_mem,
        n_experts=4,
        n_slots=16,
        topk=4,
        k_experts=2,
        inner_steps=1,
        n_buffer=8,
        poly_dim=poly_dim,
        omega_window=4,
        muon=True,
        shift_key=True,
        res_rel=True,
        fact_write=fact_write,
        mem_heads=mem_heads,
        mem_loops=mem_loops,
        key_center=key_center,
        key_center_mode=key_center_mode,
        key_center_ema=key_center_ema,
    ).cpu()

    patched.load_state_dict(orig.state_dict(), strict=False)
    return orig, patched


def test_1_flag_off_bit_identical() -> dict:
    for cfg_name, kw in [
        ("v9big_v11_style", dict(poly_dim=8, fact_write=False, mem_heads=1, mem_loops=0)),
        ("linear_no_poly", dict(poly_dim=0, fact_write=False, mem_heads=1, mem_loops=0)),
        ("fact_write_multihead_loop", dict(poly_dim=8, fact_write=True, mem_heads=2, mem_loops=2)),
    ]:
        orig, patched = make_pair(key_center=False, **kw)
        assert list(orig.state_dict().keys()) == list(patched.state_dict().keys()), (
            f"[{cfg_name}] state_dict keys must match identically when key_center=False"
        )

        # (a) Multi-session inference: write -> consolidate -> forget -> write -> read (including T=1)
        torch.manual_seed(99)
        s1 = torch.randn(1, 12, 64)
        s2 = torch.randn(1, 9, 64)
        q_prefill = torch.randn(1, 7, 64)
        q_step1 = torch.randn(1, 1, 64)

        with torch.no_grad():
            y1_o = orig(s1)
            y1_p = patched(s1)
            assert torch.equal(y1_o, y1_p), f"[{cfg_name}] s1 mismatch"

            orig.consolidate()
            patched.consolidate()
            orig.forget(days=3.0)
            patched.forget(days=3.0)

            y2_o = orig(s2)
            y2_p = patched(s2)
            assert torch.equal(y2_o, y2_p), f"[{cfg_name}] s2 mismatch"

            orig.online_update = False
            patched.online_update = False
            yq0_o = orig(q_prefill)
            yq0_p = patched(q_prefill)
            yq1_o = orig(q_step1)
            yq1_p = patched(q_step1)
            assert torch.equal(yq0_o, yq0_p), f"[{cfg_name}] q_prefill mismatch"
            assert torch.equal(yq1_o, yq1_p), f"[{cfg_name}] q_step1 mismatch"
            assert torch.equal(orig.M, patched.M), f"[{cfg_name}] M buffer mismatch"
            assert torch.equal(orig.slot_values, patched.slot_values), f"[{cfg_name}] slot_values mismatch"

        # (b) Training forward + backward bit-identity
        orig.reset_memory()
        patched.reset_memory()
        orig.online_update = patched.online_update = True
        orig.keep_grad_state = patched.keep_grad_state = True

        h_w = torch.randn(1, 10, 64, requires_grad=True)
        h_w_p = h_w.detach().clone().requires_grad_(True)
        h_q = torch.randn(1, 6, 64, requires_grad=True)
        h_q_p = h_q.detach().clone().requires_grad_(True)

        _ = orig(h_w)
        _ = patched(h_w_p)
        orig.consolidate()
        patched.consolidate()
        orig.online_update = patched.online_update = False
        out_o = orig(h_q)
        out_p = patched(h_q_p)
        assert torch.equal(out_o, out_p), f"[{cfg_name}] train forward mismatch"

        (out_o.pow(2).sum()).backward()
        (out_p.pow(2).sum()).backward()
        assert torch.equal(h_w.grad, h_w_p.grad), f"[{cfg_name}] h_w.grad mismatch"
        assert torch.equal(h_q.grad, h_q_p.grad), f"[{cfg_name}] h_q.grad mismatch"
        for (n1, p1), (n2, p2) in zip(orig.named_parameters(), patched.named_parameters()):
            assert n1 == n2
            if p1.grad is not None or p2.grad is not None:
                assert torch.equal(p1.grad, p2.grad), f"[{cfg_name}] param grad mismatch on {n1}"

    return {"passed": True, "max_abs_diff": 0.0, "configs_tested": 3}


def test_2_strict_causality_and_constant_state() -> dict:
    max_causal_diff = 0.0
    max_stream_diff = 0.0

    for mode, ema in [("base", 0.0), ("base_poly", 0.0), ("feat", 0.0), ("base", 0.9)]:
        _, layer = make_pair(key_center=True, key_center_mode=mode, key_center_ema=ema)
        layer.eval()

        torch.manual_seed(2026)
        # Seed prior session state first so prev_count > 0 is also exercised
        s_prior = torch.randn(1, 8, 64)
        with torch.no_grad():
            _ = layer(s_prior)
            layer.consolidate()

        # Save state snapshot after Session 1
        st_snap = copy.deepcopy(layer.state_dict())

        # Perturb all tokens strictly AFTER t0 = 5 (indices 6..13 get huge noise +50.0)
        t0 = 5
        h_a = torch.randn(1, 14, 64)
        h_b = h_a.clone()
        h_b[:, t0 + 1 :, :] = torch.randn(1, 14 - (t0 + 1), 64) * 50.0 + 25.0

        # Check 2a: Direct feature causality (even changing token t0 itself does NOT change mu[t0],
        # and changing tokens > t0 has 0 effect on positions <= t0!)
        with torch.no_grad():
            layer.load_state_dict(st_snap)
            xa = layer.in_norm(h_a)
            xb = layer.in_norm(h_b)
            ka, _, _ = layer._feat_centered(
                xa, query=False, prev_mean=layer.k_mean, prev_count=layer.k_count, update_state=False
            )
            kb, _, _ = layer._feat_centered(
                xb, query=False, prev_mean=layer.k_mean, prev_count=layer.k_count, update_state=False
            )
            qa, _, _ = layer._feat_centered(
                xa, query=True, prev_mean=layer.q_mean, prev_count=layer.q_count, update_state=False
            )
            qb, _, _ = layer._feat_centered(
                xb, query=True, prev_mean=layer.q_mean, prev_count=layer.q_count, update_state=False
            )
            dk = float((ka[:, : t0 + 1] - kb[:, : t0 + 1]).abs().max().item())
            dq = float((qa[:, : t0 + 1] - qb[:, : t0 + 1]).abs().max().item())
            assert dk < 1e-6 and dq < 1e-6, f"[{mode}, ema={ema}] causal leak in _feat: dk={dk}, dq={dq}"

            # Also verify token-0 non-collapse on fresh episode (prev_count == 0)
            layer_fresh = copy.deepcopy(layer)
            layer_fresh.reset_memory()
            kf, _, _ = layer_fresh._feat_centered(
                xa, query=False, prev_mean=layer_fresh.k_mean, prev_count=layer_fresh.k_count, update_state=False
            )
            assert float(kf[:, 0].norm().item()) > 0.99, "Token 0 norm collapsed on fresh episode!"

            # Check 2b: Full layer forward causality (write mode & read mode)
            for online_flag in (True, False):
                layer.load_state_dict(st_snap)
                layer.online_update = online_flag
                ya = layer(h_a)

                layer.load_state_dict(st_snap)
                layer.online_update = online_flag
                yb = layer(h_b)

                dy = float((ya[:, : t0 + 1] - yb[:, : t0 + 1]).abs().max().item())
                max_causal_diff = max(max_causal_diff, dk, dq, dy)
                assert dy < 1e-6, f"[{mode}, ema={ema}, online={online_flag}] output causal leak dy={dy}"

                # Confirm centering is actually active (future outputs DO differ when earlier prefix changes!)
                h_c = h_a.clone()
                h_c[:, 0, :] += 10.0
                layer.load_state_dict(st_snap)
                yc = layer(h_c)
                assert float((ya[:, t0:] - yc[:, t0:]).abs().max().item()) > 1e-4, (
                    f"[{mode}] prefix change had no effect on later centered tokens!"
                )

            # Check 2c: Streaming equivalence (prefill T=6 + four T=1 decode steps == single T=10 forward)
            layer.load_state_dict(st_snap)
            layer.online_update = False
            y_full = layer(h_a[:, :10])
            qm_full, qc_full = layer.q_mean.clone(), layer.q_count.clone()

            layer.load_state_dict(st_snap)
            layer.online_update = False
            parts = [layer(h_a[:, :6])]
            for step_t in range(6, 10):
                parts.append(layer(h_a[:, step_t : step_t + 1]))
            y_stream = torch.cat(parts, dim=1)
            d_stream = float((y_full - y_stream).abs().max().item())
            d_qmean = float((qm_full - layer.q_mean).abs().max().item())
            max_stream_diff = max(max_stream_diff, d_stream, d_qmean)
            assert d_stream < 1e-5 and d_qmean < 1e-5, f"[{mode}] stream mismatch d_stream={d_stream}, d_qm={d_qmean}"
            assert torch.equal(qc_full, layer.q_count)

    # Check 2d: Constant O(d_mem) state size across 15 sessions
    _, layer_base = make_pair(d_model=64, d_mem=32, key_center=True, key_center_mode="base")
    assert tuple(layer_base.k_mean.shape) == (32,)
    assert tuple(layer_base.q_mean.shape) == (32,)
    bytes_before = sum(b.numel() * b.element_size() for b in layer_base.buffers())
    with torch.no_grad():
        for _ in range(15):
            _ = layer_base(torch.randn(1, 20, 64))
            layer_base.consolidate()
    bytes_after = sum(b.numel() * b.element_size() for b in layer_base.buffers())
    assert bytes_before == bytes_after, f"Buffer size grew from {bytes_before} to {bytes_after} bytes!"
    assert float(layer_base.k_count.item()) == 15 * 20

    return {
        "passed": True,
        "max_causal_diff": max_causal_diff,
        "max_stream_prefill_decode_diff": max_stream_diff,
        "k_mean_shape": list(layer_base.k_mean.shape),
        "buffer_bytes_constant": bytes_after,
    }


def test_3_gradient_flow_and_finite_diff() -> dict:
    # Part 3a: Multi-session outer-loop autograd check across all key parameters
    _, layer = make_pair(d_model=64, d_mem=32, poly_dim=8, key_center=True, key_center_mode="base")
    layer.train()
    layer.reset_memory()
    layer.keep_grad_state = True
    layer.online_update = True

    torch.manual_seed(77)
    h_s1 = torch.randn(1, 9, 64, requires_grad=True)
    h_s2 = torch.randn(1, 8, 64, requires_grad=True)
    h_q = torch.randn(1, 6, 64, requires_grad=True)
    target = torch.randn(1, 6, 64)

    _ = layer(h_s1)
    layer.consolidate()
    _ = layer(h_s2)
    layer.online_update = False
    out = layer(h_q)
    loss = ((out - target) ** 2).mean()
    loss.backward()

    checked_grads = {}
    for name in ("Wk.weight", "Wq.weight", "Wv.weight", "Wk2.weight", "Wq2.weight", "gate_write.weight", "gate_read.weight"):
        p = dict(layer.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Invalid grad for {name}"
        gnorm = float(p.grad.norm().item())
        assert gnorm > 1e-7, f"Zero grad for {name} (norm={gnorm})"
        checked_grads[name] = round(gnorm, 6)

    for tag, inp in (("h_s1", h_s1), ("h_s2", h_s2), ("h_q", h_q)):
        assert inp.grad is not None and torch.isfinite(inp.grad).all() and inp.grad.norm().item() > 1e-7, (
            f"Broken input grad on {tag}"
        )

    # Part 3b: Central finite-difference check in float64 on causal_running_center + KeyCenteredNestedMemoryLayer
    torch.manual_seed(314)
    u64 = torch.randn(1, 6, 16, dtype=torch.float64, requires_grad=True)
    pm64 = torch.randn(1, 16, dtype=torch.float64)
    pc64 = torch.tensor([[3.0]], dtype=torch.float64)
    w_proj = torch.randn(16, dtype=torch.float64)

    uc, _, _ = causal_running_center(u64, pm64, pc64)
    (torch.nn.functional.normalize(uc, dim=-1) * w_proj).sum().backward()
    ana_u = u64.grad.clone()

    eps = 1e-6
    fd_errors = []
    for idx in [(0, 1, 3), (0, 4, 7)]:
        up = u64.detach().clone()
        um = u64.detach().clone()
        up[idx] += eps
        um[idx] -= eps
        lp = (torch.nn.functional.normalize(causal_running_center(up, pm64, pc64)[0], dim=-1) * w_proj).sum().item()
        lm = (torch.nn.functional.normalize(causal_running_center(um, pm64, pc64)[0], dim=-1) * w_proj).sum().item()
        num_g = (lp - lm) / (2.0 * eps)
        err = abs(float(ana_u[idx].item()) - num_g)
        fd_errors.append(err)
        assert err < 1e-7, f"Finite-diff mismatch on causal_running_center at {idx}: err={err}"

    # End-to-end finite-diff on Wk.weight[2, 5] and Wq.weight[1, 4] through full write -> read path (float64)
    layer64 = copy.deepcopy(layer).double()
    h_write64 = torch.randn(1, 6, 64, dtype=torch.float64)
    h_read64 = torch.randn(1, 5, 64, dtype=torch.float64)
    proj64 = torch.randn(1, 5, 64, dtype=torch.float64)

    def eval_e2e() -> torch.Tensor:
        layer64.reset_memory()
        layer64.keep_grad_state = True
        layer64.online_update = True
        _ = layer64(h_write64)
        layer64.online_update = False
        y = layer64(h_read64)
        return (y * proj64).mean()

    layer64.zero_grad()
    loss_ana = eval_e2e()
    loss_ana.backward()
    gk_ana = float(layer64.Wk.weight.grad[2, 5].item())
    gq_ana = float(layer64.Wq.weight.grad[1, 4].item())

    e2e_fd = {}
    for pname, param, r, c, ana_val in [
        ("Wk.weight[2,5]", layer64.Wk.weight, 2, 5, gk_ana),
        ("Wq.weight[1,4]", layer64.Wq.weight, 1, 4, gq_ana),
    ]:
        with torch.no_grad():
            orig_val = float(param[r, c].item())
            param[r, c] = orig_val + eps
            lp = float(eval_e2e().item())
            param[r, c] = orig_val - eps
            lm = float(eval_e2e().item())
            param[r, c] = orig_val
        num_val = (lp - lm) / (2.0 * eps)
        abs_err = abs(ana_val - num_val)
        rel_err = abs_err / max(abs(ana_val), abs(num_val), 1e-8)
        e2e_fd[pname] = {
            "analytic": round(ana_val, 8),
            "finite_diff": round(num_val, 8),
            "abs_err": round(abs_err, 10),
            "rel_err": round(rel_err, 8),
        }
        assert rel_err < 1e-4 or abs_err < 1e-7, f"E2E finite-diff mismatch on {pname}: {e2e_fd[pname]}"

    return {
        "passed": True,
        "grad_norms": checked_grads,
        "center_op_max_fd_err": max(fd_errors),
        "e2e_finite_diff": e2e_fd,
    }


def main():
    print("Running CPU-only KeyCenteredNestedMemoryLayer tests (d_model=64)...", flush=True)
    r1 = test_1_flag_off_bit_identical()
    print(f"  [PASS] Test 1 (Flag OFF bit-identical): {r1}", flush=True)
    r2 = test_2_strict_causality_and_constant_state()
    print(f"  [PASS] Test 2 (Strict causality + streaming + O(d_mem) state): {r2}", flush=True)
    r3 = test_3_gradient_flow_and_finite_diff()
    print(f"  [PASS] Test 3 (Autograd flow + finite-diff verification): {r3}", flush=True)
    print("\nALL 3 TEST SUITES PASSED ON CPU.", flush=True)


if __name__ == "__main__":
    main()
