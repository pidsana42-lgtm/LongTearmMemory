"""
Language-agnostic causal running-mean key/query centering for NestedMemoryLayer (v11 prep).

Design goals (per handoff/to_gemini/20261130-2310-v11-keyfix-prep.md):
  1. Zero language IDs / zero future lookahead: at position t, subtracts ONLY the cumulative
     (or EMA) mean of strictly preceding tokens {0, ..., t-1} within the episode before L2
     normalisation on both write keys (Wk) and read queries (Wq).
  2. Constant O(d_mem) memory state: stores running mean & scalar token count as fixed-size
     buffers (`k_mean`: (d_mem,), `q_mean`: (d_mem,), `k_count`: (1,), `q_count`: (1,)) so state
     carries cleanly across turns, sessions, and T=1 autoregressive decode steps without growing
     with message count.
  3. Default off (`key_center=False`): executes the exact original `NestedMemoryLayer` code path
     and 5-tuple `_grad_state`, producing bit-for-bit identical outputs and gradients.
"""
from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from Model.nested_memory import NestedMemoryLayer

CenterMode = Literal["base", "base_poly", "feat"]


def causal_running_center(
    u: torch.Tensor,
    prev_mean: torch.Tensor,
    prev_count: torch.Tensor,
    ema_beta: float = 0.0,
    update_state: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Strictly causal running-mean centering along the token axis without future leakage.

    Args:
        u: (B, T, D) sequence of unnormalised features, OR (N, D) 2D batch of non-sequential cues
           (used by `_consolidate_own` and `train_v4.recall_loss`).
        prev_mean: (B, D) or (D,) running mean accumulated from strictly prior calls in this episode.
        prev_count: (B, 1) or (1,) number of prior tokens accumulated in this episode.
        ema_beta: 0.0 = exact cumulative arithmetic mean of strictly preceding tokens (< t).
                  (0, 1) = causal exponential moving average with decay `ema_beta` over tokens < t.
        update_state: if False, centers `u` against `(prev_mean, prev_count)` (or causally within `u`
                      without advancing the returned state).

    Returns:
        (u_centered, next_mean, next_count) where:
          - At t=0 of a fresh episode (`prev_count == 0`), `mu_0 = 0` so `u_centered[:, 0] = u[:, 0]`
            (avoids `u_0 - u_0 = 0` norm collapse!).
          - For any `prev_count + t > 0`, `mu_t` depends ONLY on `prev_mean, prev_count` and `u[:, :t]`
            (strictly `< t`; changing `u[:, t:]` has exact zero effect on `mu[:, t]` and `u_centered[:, :t]`).
          - Streaming / chunk invariant: running on `u[:, :k]` then `u[:, k:]` produces the exact same
            centered vectors and final `(next_mean, next_count)` as running on `u` in one call.
    """
    # 2D path: non-sequential batch of cues (e.g. episodic consolidation replay or dense recall_loss)
    if u.dim() == 2:
        pm = prev_mean[0] if prev_mean.dim() == 2 else prev_mean
        pc = prev_count[0] if prev_count.dim() == 2 else prev_count
        has_hist = (pc > 0).to(u.dtype)  # (1,)
        u_c = u - pm.unsqueeze(0) * has_hist
        return u_c, prev_mean, prev_count

    if u.dim() != 3:
        raise ValueError(f"Expected 2D or 3D tensor in causal_running_center, got shape {tuple(u.shape)}")

    B, T, D = u.shape
    pm = prev_mean.unsqueeze(0).expand(B, -1) if prev_mean.dim() == 1 else prev_mean
    pc = prev_count.unsqueeze(0).expand(B, -1) if prev_count.dim() == 1 else prev_count

    if T == 0:
        return u, pm, pc

    if ema_beta <= 0.0:
        # Exact arithmetic mean of strictly prior tokens:
        #   csum_excl[:, t] = pm * pc + sum_{j=0}^{t-1} u[:, j]
        #   cnt_excl[:, t]  = pc + t
        prev_sum = pm * pc  # (B, D)
        csum_incl = torch.cumsum(u, dim=1)  # (B, T, D)
        csum_excl = prev_sum.unsqueeze(1) + csum_incl - u  # (B, T, D), depends only on indices < t
        steps = torch.arange(T, device=u.device, dtype=u.dtype).view(1, T, 1)
        cnt_excl = pc.unsqueeze(1) + steps  # (B, T, 1)
        mu = torch.where(cnt_excl > 0.0, csum_excl / cnt_excl.clamp(min=1.0), torch.zeros_like(u))
        u_centered = u - mu
        if not update_state:
            return u_centered, pm, pc
        next_count = pc + float(T)
        next_mean = (prev_sum + csum_incl[:, -1, :]) / next_count.clamp(min=1.0)
        return u_centered, next_mean, next_count

    # Causal EMA mode (`0 < ema_beta < 1`): mu_t uses EMA state strictly before token t
    m_cur = pm
    c_cur = pc
    outs = []
    for t in range(T):
        has_prev = (c_cur > 0.0).to(u.dtype)  # (B, 1)
        outs.append(u[:, t, :] - m_cur * has_prev)
        # Update EMA after reading token t: first ever token initialises m_cur = u[:, 0]
        m_next_ema = ema_beta * m_cur + (1.0 - ema_beta) * u[:, t, :]
        m_cur = torch.where(c_cur > 0.0, m_next_ema, u[:, t, :])
        c_cur = c_cur + 1.0
    u_centered = torch.stack(outs, dim=1)
    if not update_state:
        return u_centered, pm, pc
    return u_centered, m_cur, c_cur


class KeyCenteredNestedMemoryLayer(NestedMemoryLayer):
    """
    Drop-in subclass of `NestedMemoryLayer` adding causal episode running-mean key/query centering.

    When `key_center=False` (the default):
      - No extra buffers are registered (`state_dict()` keys match `NestedMemoryLayer` 100%).
      - `_grad_state` remains the exact 5-tuple `(M, S, V, bx, bs)`.
      - `forward()` delegates directly to `super().forward(h)`, guaranteeing bit-identical output.

    When `key_center=True`:
      - Registers constant-size buffers:
          * `k_mean`: `(center_dim,)`, `k_count`: `(1,)`
          * `q_mean`: `(center_dim,)`, `q_count`: `(1,)`
        where `center_dim = d_mem` for `center_mode="base"` (default), `d_mem + poly_dim` for
        `"base_poly"`, or `d_key` for `"feat"`.
      - Carries `(km, kc, qm, qc)` inside `_grad_state` during outer-loop training (`keep_grad_state=True`)
        so `train_v4.py` multi-question state snapshots/rewinds (`m._grad_state`) work out of the box.
    """

    def __init__(
        self,
        *args,
        key_center: bool = False,
        key_center_mode: CenterMode = "base",
        key_center_ema: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.key_center = bool(key_center)
        self.key_center_mode: CenterMode = key_center_mode
        self.key_center_ema = float(key_center_ema)

        if self.key_center:
            if key_center_mode == "base":
                cdim = self.d_mem
            elif key_center_mode == "base_poly":
                cdim = self.d_mem + max(0, self.poly_dim)
            elif key_center_mode == "feat":
                cdim = self.d_key
            else:
                raise ValueError(f"Unknown key_center_mode={key_center_mode!r}")
            self.center_dim = cdim
            self.register_buffer("k_mean", torch.zeros(cdim, dtype=torch.float32))
            self.register_buffer("q_mean", torch.zeros(cdim, dtype=torch.float32))
            self.register_buffer("k_count", torch.zeros(1, dtype=torch.float32))
            self.register_buffer("q_count", torch.zeros(1, dtype=torch.float32))
        else:
            self.center_dim = 0

    # ------------------------------------------------------------------ state helpers
    def _current_full_state(self, B: int) -> tuple[torch.Tensor, ...]:
        if torch.is_grad_enabled() and self._grad_state is not None:
            if len(self._grad_state) == 9:
                return self._grad_state
            # Backward-compat if external caller reset _grad_state to a 5-tuple (M, S, V, bx, bs)
            M, S, V, bx, bs = self._grad_state
            km = self.k_mean.unsqueeze(0).expand(B, -1).clone()
            kc = self.k_count.unsqueeze(0).expand(B, -1).clone()
            qm = self.q_mean.unsqueeze(0).expand(B, -1).clone()
            qc = self.q_count.unsqueeze(0).expand(B, -1).clone()
            return M, S, V, bx, bs, km, kc, qm, qc

        M, S, V, bx, bs = super()._current_state(B)
        km = self.k_mean.unsqueeze(0).expand(B, -1).clone()
        kc = self.k_count.unsqueeze(0).expand(B, -1).clone()
        qm = self.q_mean.unsqueeze(0).expand(B, -1).clone()
        qc = self.q_count.unsqueeze(0).expand(B, -1).clone()
        return M, S, V, bx, bs, km, kc, qm, qc

    def _commit_full_state(self, M, S, V, bx, bs, km, kc, qm, qc) -> None:
        if torch.is_grad_enabled() and self.keep_grad_state:
            self._grad_state = (M, S, V, bx, bs, km, kc, qm, qc)
        elif not torch.is_grad_enabled():
            self.M.copy_(M[0].detach())
            self.S.copy_(S[0].detach())
            self.slot_values.copy_(V.detach())
            self.ep_x.copy_(bx.detach())
            self.ep_s.copy_(bs.detach())
            self.k_mean.copy_(km[0].detach())
            self.k_count.copy_(kc[0].detach())
            self.q_mean.copy_(qm[0].detach())
            self.q_count.copy_(qc[0].detach())

    @torch.no_grad()
    def _reset_own(self) -> None:
        super()._reset_own()
        if getattr(self, "key_center", False):
            self.k_mean.zero_()
            self.q_mean.zero_()
            self.k_count.zero_()
            self.q_count.zero_()

    # ------------------------------------------------------------------ centered feature maps
    def _feat_centered(
        self,
        x: torch.Tensor,
        query: bool,
        prev_mean: torch.Tensor,
        prev_count: torch.Tensor,
        update_state: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base = (self.Wq if query else self.Wk)(x)  # (..., d_mem)

        if self.key_center_mode == "base":
            base_c, next_m, next_c = causal_running_center(
                base, prev_mean, prev_count, ema_beta=self.key_center_ema, update_state=update_state
            )
            if self.poly_dim <= 0:
                f = F.normalize(base_c, dim=-1)
            else:
                p = F.normalize((self.Wq2 if query else self.Wk2)(x), dim=-1)
                outer = (p.unsqueeze(-1) * p.unsqueeze(-2)).flatten(-2)
                f = F.normalize(torch.cat([F.normalize(base_c, dim=-1), outer], dim=-1), dim=-1)

        elif self.key_center_mode == "base_poly":
            if self.poly_dim <= 0:
                base_c, next_m, next_c = causal_running_center(
                    base, prev_mean, prev_count, ema_beta=self.key_center_ema, update_state=update_state
                )
                f = F.normalize(base_c, dim=-1)
            else:
                p2 = (self.Wq2 if query else self.Wk2)(x)
                cat_in = torch.cat([base, p2], dim=-1)
                cat_c, next_m, next_c = causal_running_center(
                    cat_in, prev_mean, prev_count, ema_beta=self.key_center_ema, update_state=update_state
                )
                base_c, p2_c = cat_c[..., : self.d_mem], cat_c[..., self.d_mem :]
                p = F.normalize(p2_c, dim=-1)
                outer = (p.unsqueeze(-1) * p.unsqueeze(-2)).flatten(-2)
                f = F.normalize(torch.cat([F.normalize(base_c, dim=-1), outer], dim=-1), dim=-1)

        else:  # "feat": center full unnormalised feature right before final L2 normalisation
            if self.poly_dim <= 0:
                unnorm = base
            else:
                p = F.normalize((self.Wq2 if query else self.Wk2)(x), dim=-1)
                outer = (p.unsqueeze(-1) * p.unsqueeze(-2)).flatten(-2)
                unnorm = torch.cat([F.normalize(base, dim=-1), outer], dim=-1)
            unnorm_c, next_m, next_c = causal_running_center(
                unnorm, prev_mean, prev_count, ema_beta=self.key_center_ema, update_state=update_state
            )
            f = F.normalize(unnorm_c, dim=-1)

        if self.mem_heads > 1:
            H, ck = self.mem_heads, self.d_key // self.mem_heads
            main = f[..., : H * ck].reshape(*f.shape[:-1], H, ck)
            f = torch.cat([(F.normalize(main, dim=-1) / H ** 0.5).flatten(-2), f[..., H * ck :]], dim=-1)
        return f, next_m, next_c

    def _feat(self, x: torch.Tensor, query: bool) -> torch.Tensor:
        """
        Compatibility entrypoint for 2D callers (`_consolidate_own`, `train_v4.recall_loss`) and
        direct probe inspection. When `key_center=False`, delegates to `super()._feat` untouched.
        """
        if not self.key_center:
            return super()._feat(x, query=query)
        B = x.shape[0] if x.dim() == 3 else 1
        _, _, _, _, _, km, kc, qm, qc = self._current_full_state(B)
        pm, pc = (qm, qc) if query else (km, kc)
        f, _, _ = self._feat_centered(x, query=query, prev_mean=pm, prev_count=pc, update_state=False)
        return f

    # ------------------------------------------------------------------ consolidation
    def _consolidate_own(self) -> dict:
        if not self.key_center:
            return super()._consolidate_own()

        M, S, V, bx, bs, km, kc, qm, qc = self._current_full_state(1)
        valid = (bs >= 0).float()
        if valid.sum() == 0:
            return {"consolidated": 0}

        x = bx  # (N, d_model), 2D buffered cues -> centered against current qm without advancing qc
        q, _, _ = self._feat_centered(x, query=True, prev_mean=qm, prev_count=qc, update_state=False)
        recall = self.fast_out(self._mem_read(M[:1], q[None])[0])  # (N, d_model)
        value = self.slot_val_proj(x) + recall

        c = torch.sigmoid(self.gate_consol(x)).squeeze(-1) * bs.clamp(min=0.0) * valid
        self.last_consol_gate = c

        E, Sn, D = V.shape
        exp_idx = self.router(x).argmax(dim=-1)
        keys_norm = F.normalize(self.slot_keys, dim=-1)
        sims = torch.einsum("nd,esd->nes", F.normalize(x, dim=-1), keys_norm)
        slot_idx = sims[torch.arange(x.shape[0], device=x.device), exp_idx].argmax(dim=-1)
        flat = exp_idx * Sn + slot_idx

        w_sum = torch.zeros(E * Sn, device=x.device, dtype=x.dtype).index_add(0, flat, c)
        v_sum = torch.zeros(E * Sn, D, device=x.device, dtype=x.dtype).index_add(0, flat, c[:, None] * value)
        rate = w_sum.clamp(max=1.0)[:, None]
        target = v_sum / w_sum.clamp(min=1e-6)[:, None]
        V_new = ((1.0 - rate) * V.reshape(E * Sn, D) + rate * target).reshape(E, Sn, D)

        empty_x = torch.zeros_like(bx)
        empty_s = torch.full_like(bs, -1.0)
        self._commit_full_state(M, S, V_new, empty_x, empty_s, km, kc, qm, qc)
        return {"consolidated": int(valid.sum().item()), "consol_gate_mean": float((c.sum() / valid.sum()).item())}

    # ------------------------------------------------------------------ forward
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.key_center:
            return super().forward(h)

        orig_dtype = h.dtype
        B, T, _ = h.shape
        x = self.in_norm(h.float())

        g_read = torch.sigmoid(self.gate_read(x))
        g_write = torch.sigmoid(self.gate_write(x))
        if T > 1 or self.last_gate is None:
            self.last_gate = g_read
            self.last_write_gate = g_write

        do_write = self.online_update and (T > 1)
        M, S, V, bx, bs, km, kc, qm, qc = self._current_full_state(B)

        # 1) Query feature & fast read from incoming memory (advances qm, qc causally across prefill & T=1 decode)
        q, qm, qc = self._feat_centered(x, query=True, prev_mean=qm, prev_count=qc, update_state=True)
        v = self.Wv(x)
        y_fast = self.fast_out(self._mem_read(M, q))

        if torch.is_grad_enabled() and T > 1:
            self.last_y_fast = y_fast
            self.last_x_in = x

        # 2) Online write into M (computes & advances km, kc ONLY when writing)
        if do_write and self.fact_write:
            xc = self._pool(x, self.ctx_score(x), self.fact_ctx, 1, self.ctx_pos)
            xv = self._pool(x, self.val_score(x), self.fact_span - 1, 0, self.val_pos)
            k, km, kc = self._feat_centered(xc, query=False, prev_mean=km, prev_count=kc, update_state=True)
            v = self.Wv(xv)
            g_fact = torch.sigmoid(self.gate_fact(x)) * g_write
            self.last_fact_gate = g_fact
            xg, gw_pair, bx_src = x, g_fact, xc
            Tw = T
            theta = torch.sigmoid(self.gate_lr(xg)) * gw_pair * self.max_lr
            eta = torch.sigmoid(self.gate_mom(xg))
            alpha = torch.sigmoid(self.gate_forget(xg)) * gw_pair * self.max_forget
            if self.update_rule == "gdn2":
                b = torch.sigmoid(self.W_b(xg)) * gw_pair
                wv = torch.sigmoid(self.W_w(xg)) * gw_pair * v
                g = -torch.exp(self.A_log) * F.softplus(self.W_f(xg)) * gw_pair
                for t in range(Tw):
                    M_bar = M * torch.exp(g[:, t])[:, None, :]
                    r = torch.einsum("bij,bj->bi", M_bar, b[:, t] * k[:, t])
                    M = M_bar + torch.einsum("bi,bj->bij", wv[:, t] - r, k[:, t])
                    if self.mem_heads > 1:
                        M = M * self.head_mask
                Tw = 0
            c = self.omega_window
            for t in range(Tw):
                if c <= 1:
                    grad = self._mem_grad(M, k[:, t], v[:, t])
                else:
                    lo = max(0, t - c + 1)
                    grad = self._mem_grad(M, k[:, lo : t + 1], v[:, lo : t + 1], gw_pair[:, lo : t + 1, 0]) / (t + 1 - lo)
                if self.muon:
                    S = eta[:, t, :, None] * S - grad
                    M = (1.0 - alpha[:, t, :, None]) * M + theta[:, t, :, None] * self._newton_schulz(S, self.muon_steps)
                else:
                    S = eta[:, t, :, None] * S - theta[:, t, :, None] * grad
                    M = (1.0 - alpha[:, t, :, None]) * M + S
                if self.mem_heads > 1:
                    M = M * self.head_mask
            all_x = torch.cat([bx, bx_src.reshape(-1, self.d_model)], dim=0)
            all_s = torch.cat([bs, gw_pair.reshape(-1)], dim=0)
            top = all_s.topk(min(self.n_buffer, all_s.numel())).indices
            bx, bs = all_x[top], all_s[top]

        elif do_write:
            k, km, kc = self._feat_centered(x, query=False, prev_mean=km, prev_count=kc, update_state=True)
            if self.shift_key:
                k, v, xg, gw_pair, bx_src = k[:, :-1], v[:, 1:], x[:, 1:], g_write[:, 1:], x[:, :-1]
            else:
                xg, gw_pair, bx_src = x, g_write, x
            Tw = k.shape[1]
            theta = torch.sigmoid(self.gate_lr(xg)) * gw_pair * self.max_lr
            eta = torch.sigmoid(self.gate_mom(xg))
            alpha = torch.sigmoid(self.gate_forget(xg)) * gw_pair * self.max_forget
            c = self.omega_window
            for _ in range(self.inner_steps):
                for t in range(Tw):
                    if self.mem_loops > 0:
                        lo = max(0, t - c + 1)
                        grad = self._mem_grad(
                            M, k[:, lo : t + 1], v[:, lo : t + 1], gw_pair[:, lo : t + 1, 0] if c > 1 else None
                        ) / (t + 1 - lo)
                    elif c <= 1:
                        err = torch.einsum("bij,bj->bi", M, k[:, t]) - v[:, t]
                        grad = 2.0 * torch.einsum("bi,bj->bij", err, k[:, t])
                    else:
                        lo = max(0, t - c + 1)
                        kw, vw = k[:, lo : t + 1], v[:, lo : t + 1]
                        gw = gw_pair[:, lo : t + 1, 0]
                        err = torch.einsum("bij,bwj->bwi", M, kw) - vw
                        grad = 2.0 * torch.einsum("bw,bwi,bwj->bij", gw, err, kw) / kw.shape[1]
                    if self.muon:
                        S = eta[:, t, :, None] * S - grad
                        M = (1.0 - alpha[:, t, :, None]) * M + theta[:, t, :, None] * self._newton_schulz(S, self.muon_steps)
                    else:
                        S = eta[:, t, :, None] * S - theta[:, t, :, None] * grad
                        M = (1.0 - alpha[:, t, :, None]) * M + S
                    if self.mem_heads > 1:
                        M = M * self.head_mask

            all_x = torch.cat([bx, bx_src.reshape(-1, self.d_model)], dim=0)
            all_s = torch.cat([bs, gw_pair.reshape(-1)], dim=0)
            top = all_s.topk(min(self.n_buffer, all_s.numel())).indices
            bx, bs = all_x[top], all_s[top]

        # 3) Long-term routed slot read
        r_logits = self.router(x)
        top_exp = r_logits.topk(min(self.k_experts, self.n_experts), dim=-1)
        w_exp = F.softmax(top_exp.values, dim=-1)

        keys_norm = F.normalize(self.slot_keys, dim=-1)
        x_norm = F.normalize(x, dim=-1)
        y_med = torch.zeros_like(x)
        for e in range(self.n_experts):
            we = (w_exp * (top_exp.indices == e)).sum(dim=-1, keepdim=True)
            if not we.any():
                continue
            scores = torch.einsum("btd,sd->bts", x_norm, keys_norm[e])
            top_s = scores.topk(min(self.topk, self.n_slots), dim=-1)
            w_s = F.softmax(top_s.values * 5.0, dim=-1)
            read_e = (w_s.unsqueeze(-1) * V[e][top_s.indices]).sum(dim=-2)
            y_med = y_med + we * self.expert_strength[e] * read_e

        # Commit state: note that during inference reads (B == 1, not do_write), qm/qc ALSO commit
        # so T=1 autoregressive decode steps continue smoothly from prefill's running mean!
        if do_write or (not torch.is_grad_enabled() and B == 1) or (torch.is_grad_enabled() and self.keep_grad_state):
            if B == 1 or torch.is_grad_enabled():
                self._commit_full_state(M, S, V, bx, bs, km, kc, qm, qc)

        mem_raw = y_fast + y_med
        if mem_raw.abs().max() < 1e-7:
            mem_normed = torch.zeros_like(x)
        else:
            mem_normed = self.out_norm(mem_raw) * self.res_scale.clamp(-1.0, 1.0)
            if self.res_rel:
                mem_normed = mem_normed * h.float().pow(2).mean(-1, keepdim=True).sqrt().detach()

        out_h = h.float() + g_read * mem_normed
        return out_h.to(orig_dtype)
