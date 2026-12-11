from __future__ import annotations

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class NestedMemoryLayer(nn.Module):
    """
    Nested Learning memory layer embedded inside ONE unified model (short -> medium -> long):

      - Short-term  : the base LLM's own softmax attention over the current chat context (not here).
      - Medium-term : Loop 1, Titans-style linear associative memory (M, S), written online on
                      every prefill token, gated per token by the neural gate_write. Fades fast.
      - Long-term   : Loop 2, routed slot memory (slot_values) with softmax read. It is NOT written
                      during chat. At the end of a chat, consolidate() replays the most salient
                      tokens of the session (episodic buffer, ranked by gate_write) through M and
                      writes what the neural gate_consol deems important into the matching slots.
                      Forward-only, no backprop, no hard-coded rules. Fades slowly.
      - Skills      : Loop 3, meta-parameters (Wk/Wv/Wq, gates, router, slot_keys, ...) learned
                      only in outer-loop training: HOW to memorize, not WHAT.
    """

    def __init__(
        self,
        d_model: int,
        d_mem: int = 256,
        n_experts: int = 8,
        n_slots: int = 256,
        topk: int = 16,
        k_experts: int = 2,
        max_lr: float = 0.25,
        max_forget: float = 0.05,
        inner_steps: int = 4,
        n_buffer: int = 64,
        poly_dim: int = 0,
        omega_window: int = 1,
        muon: bool = False,
        muon_steps: int = 3,
        shift_key: bool = False,
        res_rel: bool = False,
        fact_write: bool = False,
        fact_ctx: int = 24,
        fact_span: int = 8,
        mem_loops: int = 0,
        mem_untied: bool = False,
        update_rule: str = "atlas",
        mem_heads: int = 1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.n_experts = n_experts
        self.n_slots = n_slots
        self.topk = topk
        self.k_experts = k_experts
        self.max_lr = max_lr
        self.max_forget = max_forget
        self.inner_steps = inner_steps
        self.n_buffer = n_buffer
        # --- Atlas options (all off = Titans-style baseline) ---
        self.poly_dim = poly_dim            # polynomial feature map: extra key dims = poly_dim**2
        self.omega_window = max(1, omega_window)  # Omega rule: update from a sliding window of tokens
        self.muon = muon                    # Muon: Newton-Schulz orthogonalised momentum update
        self.muon_steps = muon_steps
        self.d_key = d_mem + poly_dim * poly_dim
        # v10x: UNTIED depth -- mem_loops different residual blocks [M1 | B1 | ... | BL] (hourglass: narrow d_mem, deep)
        self.mem_untied = bool(mem_untied) and mem_loops > 0
        self.n_blocks = (mem_loops if self.mem_untied else 1) if mem_loops > 0 else 0
        self.d_state = self.d_key + d_mem * self.n_blocks   # columns of M ([M1 | Bl] looped, [M1 | B1..BL] untied)
        # v3: write pairs (key of token t-1 -> value of token t), so a query at token t recalls what FOLLOWED
        # a similar context when it was told ("...ชื่อ" -> name). Same-token k/v cannot retrieve anything new.
        self.shift_key = shift_key
        # v3: memory injection scaled to the residual stream's own RMS (a fixed 0.15 was drowned by |h|)
        self.res_rel = res_rel
        # v6: FACT-level writes (like FFN key-value memories in LLMs). Instead of one token->next-token pair per token,
        # each position t can write ONE association: key = learned attention-pool of the preceding context
        # (subject + relation), value = learned attention-pool of the span ending at t (the object). A learned fact
        # gate decides where a fact is complete; trained by recall + a sparsity loss only (no hand rules).
        self.fact_write = fact_write
        self.fact_ctx, self.fact_span = fact_ctx, fact_span
        # v7: DEEP looped memory -- ONE residual block reused `mem_loops` rounds (weight-tied, like a looped
        # transformer):  h0 = M1 k ;  h_{i+1} = h_i + Bl gelu(h_i) ;  read = h_L.  M1 and Bl are both fast weights,
        # packed in M = [M1 | Bl] (d_mem x (d_key + d_mem)), so state / forgetting / saving stay unchanged.
        # Bl starts at zero -> exactly the linear memory of v5b/v6 until the write rule learns to use the loop.
        self.mem_loops = mem_loops
        # v6g2: Gated DeltaNet-2 write rule (Hatamizadeh, Choi, Kautz 2026, arXiv 2605.22791) -- decoupled
        # channel-wise ERASE gate b (key side: which read directions of the old memory are removed) and WRITE gate w
        # (value side: which value coordinates are committed), plus channel-wise log-decay. In our M = S^T form:
        #   M_bar = M Diag(alpha) ;  r = M_bar (b*k) ;  M = M_bar + (w*v - r) k^T
        # Erasing only the key directions a new fact uses is what should stop one fact overwriting another.
        self.update_rule = update_rule
        # multi-head M (v9): H independent memories inside the SAME M (block-diagonal), each key normalised per head.
        # A new fact then disturbs mainly the heads its key lands in, not the whole table (cf. theta-gamma slots).
        self.mem_heads = mem_heads

        self.in_norm = nn.RMSNorm(d_model, dtype=torch.float32)
        self.out_norm = nn.RMSNorm(d_model, dtype=torch.float32)

        # --- Loop 1: Medium-term token-level associative memory (M, S) ---
        self.Wk = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.Wv = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.Wq = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.fast_out = nn.Linear(d_mem, d_model, bias=False, dtype=torch.float32)
        if poly_dim > 0:
            self.Wk2 = nn.Linear(d_model, poly_dim, bias=False, dtype=torch.float32)
            self.Wq2 = nn.Linear(d_model, poly_dim, bias=False, dtype=torch.float32)
        self.gate_lr = nn.Linear(d_model, 1, dtype=torch.float32)
        self.gate_mom = nn.Linear(d_model, 1, dtype=torch.float32)
        self.gate_forget = nn.Linear(d_model, 1, dtype=torch.float32)
        self.register_buffer("M", torch.zeros(d_mem, self.d_state, dtype=torch.float32))
        if mem_heads > 1:   # block-diagonal head mask over [M1 | Bl]; not saved (derived from the shapes)
            hm = torch.zeros(d_mem, self.d_state)
            rv, ck = d_mem // mem_heads, self.d_key // mem_heads
            for h in range(mem_heads):
                r1 = d_mem if h == mem_heads - 1 else (h + 1) * rv
                c1 = self.d_key if h == mem_heads - 1 else (h + 1) * ck
                hm[h * rv:r1, h * ck:c1] = 1.0
                if self.d_state > self.d_key:   # looped block: each head loops within itself
                    hm[h * rv:r1, self.d_key + h * rv:self.d_key + r1] = 1.0
            self.register_buffer("head_mask", hm, persistent=False)
        self.register_buffer("S", torch.zeros(d_mem, self.d_state, dtype=torch.float32))

        # --- Loop 2: Long-term routed slot memory (slot_values, expert_strength) ---
        _svd = int(os.environ.get("SLOT_VAL_DIM", "0"))
        self.slot_val_dim = _svd if (_svd > 0 and _svd < d_model) else d_model
        self.router = nn.Linear(d_model, n_experts, bias=False, dtype=torch.float32)
        self.slot_val_proj = nn.Linear(d_model, d_model, bias=False, dtype=torch.float32)
        if self.slot_val_dim < d_model:
            self.slot_val_down = nn.Linear(d_model, self.slot_val_dim, bias=False, dtype=torch.float32)
            self.slot_val_up = nn.Linear(self.slot_val_dim, d_model, bias=False, dtype=torch.float32)
            nn.init.orthogonal_(self.slot_val_down.weight)
            with torch.no_grad():
                self.slot_val_up.weight.copy_(self.slot_val_down.weight.T)
        self.gate_slot_lr = nn.Linear(d_model, 1, dtype=torch.float32)  # kept for checkpoint compat
        self.slot_keys = nn.Parameter(
            torch.randn(n_experts, n_slots, d_model, dtype=torch.float32) * (d_model ** -0.5)
        )
        self.register_buffer(
            "slot_values", torch.zeros(n_experts, n_slots, self.slot_val_dim, dtype=torch.float32)
        )
        if os.environ.get("SLOT_CENTER", "0") == "1":
            self.register_buffer("slot_mu", torch.zeros(d_model, dtype=torch.float32))
        self.register_buffer(
            "expert_strength", torch.ones(n_experts, dtype=torch.float32)
        )
        if os.environ.get("ROUTER_BAL", "0") == "1":   # v23 (DeepSeek-V3 aux-loss-free balancing, arXiv 2408.15664)
            self.register_buffer("router_bias", torch.zeros(n_experts, dtype=torch.float32))
        # v24 SLOT_ATTN: learned (low-rank, residual) query/key projections for the long-term slot address — the slot read
        # becomes a learned cross-attention instead of raw cos(x, slot_key). B is zero-init -> identical to the old read at step 0.
        self.slot_attn = int(os.environ.get("SLOT_ATTN", "0"))
        if self.slot_attn > 0:
            r = self.slot_attn
            self.sq_A = nn.Linear(d_model, r, bias=False, dtype=torch.float32)
            self.sq_B = nn.Linear(r, d_model, bias=False, dtype=torch.float32)
            self.sk_A = nn.Linear(d_model, r, bias=False, dtype=torch.float32)
            self.sk_B = nn.Linear(r, d_model, bias=False, dtype=torch.float32)
            nn.init.zeros_(self.sq_B.weight); nn.init.zeros_(self.sk_B.weight)
        # v25 SLOT_CONV=k (Carbon a16, fla ShortConvolution): causal depthwise conv over the last k tokens added (zero-init, residual)
        # to the slot-address query, so "my wife's name" != "my boss's name" (binds the relation word to the question frame).
        self.slot_conv = int(os.environ.get("SLOT_CONV", "0"))
        if self.slot_conv > 1:
            self.sc_w = nn.Parameter(torch.zeros(d_model, self.slot_conv, dtype=torch.float32))   # (D, k), tap k-1 = current token

        # --- Episodic buffer: salient tokens of the current session, waiting for consolidation ---
        self.register_buffer("ep_x", torch.zeros(n_buffer, d_model, dtype=torch.float32))
        self.register_buffer("ep_s", torch.full((n_buffer,), -1.0, dtype=torch.float32))  # -1 = empty

        # --- Neural gates (pure architecture control) ---
        self.gate_read = nn.Linear(d_model, 1, dtype=torch.float32)
        nn.init.constant_(self.gate_read.bias, -1.5)
        self.gate_write = nn.Linear(d_model, 1, dtype=torch.float32)
        nn.init.constant_(self.gate_write.bias, 0.0)
        self.gate_consol = nn.Linear(d_model, 1, dtype=torch.float32)
        nn.init.constant_(self.gate_consol.bias, 0.0)
        if update_rule == "gdn2":
            self.W_b = nn.Linear(d_model, self.d_key, dtype=torch.float32)   # erase gate (key channels)
            self.W_w = nn.Linear(d_model, d_mem, dtype=torch.float32)        # write gate (value channels)
            self.W_f = nn.Linear(d_model, self.d_key, dtype=torch.float32)   # decay (key channels)
            for m in (self.W_b, self.W_w):
                nn.init.zeros_(m.weight)
                nn.init.constant_(m.bias, 2.0)                                # start ~0.88: near-full delta rule
            nn.init.zeros_(self.W_f.weight)
            nn.init.constant_(self.W_f.bias, -6.0)                            # start almost no decay
            self.A_log = nn.Parameter(torch.zeros(self.d_key, dtype=torch.float32))
        if fact_write:
            self.gate_fact = nn.Linear(d_model, 1, dtype=torch.float32)
            # starts OPEN (~88%): v6f step-500 diagnosis -- a closed start (-2) left M almost empty (|M| 0.05), so
            # reads gave no gradient to open it (chicken-and-egg). Sparsity is added later in training instead.
            nn.init.zeros_(self.gate_fact.weight)
            nn.init.constant_(self.gate_fact.bias, 2.0)
            self.ctx_score = nn.Linear(d_model, 1, dtype=torch.float32)
            self.val_score = nn.Linear(d_model, 1, dtype=torch.float32)
            for m in (self.ctx_score, self.val_score):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
            # position bias inside each pooling window; init = exactly v5b's shift_key pair (key from token t-1,
            # value from token t), so v6 starts as v5b and LEARNS to widen to subject+relation / object spans
            self.ctx_pos = nn.Parameter(torch.zeros(fact_ctx, dtype=torch.float32))
            self.val_pos = nn.Parameter(torch.zeros(fact_span, dtype=torch.float32))
            with torch.no_grad():
                self.ctx_pos[-1] = 8.0      # window t-ctx .. t-1 : last slot = token t-1
                self.val_pos[-1] = 8.0      # window t-span+1 .. t : last slot = token t
        self.last_fact_gate: torch.Tensor | None = None
        self.res_scale = nn.Parameter(torch.tensor(0.5 if res_rel else 0.15, dtype=torch.float32))

        self.online_update: bool = True
        self.keep_grad_state: bool = False
        # (M, S, V, buf_x, buf_s) carried with autograd during outer-loop training
        self._grad_state: tuple[torch.Tensor, ...] | None = None
        self.last_gate: torch.Tensor | None = None
        self.last_write_gate: torch.Tensor | None = None
        self.last_consol_gate: torch.Tensor | None = None
        self.last_y_fast: torch.Tensor | None = None  # raw medium-memory read (for the training read loss)
        self.last_x_in: torch.Tensor | None = None

        # v20 (2026-12-02): read-side "found vs not found". out_norm erased the read magnitude and gate_read only saw x,
        # so a miss was injected at full strength. MEM_ABSTAIN=carbon (Gemini design): pre-norm confidence features +
        # ridge familiarity over a fixed key-Gram G_fam -> p_found; miss -> learned [ABSENT] vector.
        # MEM_ABSTAIN=gate (Claude design): same pre-norm features (no G_fam, no [ABSENT]) only modulate gate_read.
        self.abstain = os.environ.get("MEM_ABSTAIN", "")
        self.last_p_found: torch.Tensor | None = None
        self._gfam_grad: torch.Tensor | None = None
        if self.abstain == "carbon":
            self.register_buffer("G_fam", torch.zeros(d_mem, d_mem, dtype=torch.float32))
            self.fam_lam = float(os.environ.get("FAM_LAM", 0.5))
            self.conf_x = nn.Linear(d_model, 16, dtype=torch.float32)
            self.conf_mlp = nn.Linear(16 + 5, 1, dtype=torch.float32)
            nn.init.zeros_(self.conf_mlp.weight)
            nn.init.constant_(self.conf_mlp.bias, float(os.environ.get("CONF_BIAS", 2.5)))   # 2.5 -> p_found ~0.92 at step 0
            self.conf_feat = os.environ.get("CONF_FEAT", "")    # v21 (Carbon a4): "bounded" = squashed feats + causal cummax
            self.conf_w3 = nn.Parameter(torch.tensor(0.0))      # softplus(w3) >= 0: more familiarity -> more found
            if os.environ.get("SLOT_CONF", "0") == "1":
                self.conf_w5 = nn.Parameter(torch.tensor(-1.5))  # v23s (Carbon a13): softplus(-1.5)=.20, small step-0 shift but can grow within 250 steps
            self.e_absent = nn.Parameter(torch.randn(d_model, dtype=torch.float32) * 0.02)
            # v21 (user idea): on a miss, still pass the NEAREST memory along with [ABSENT], so the model can say
            # "you never told me X, but you told me Y". near_w = sigmoid(near_logit) starts at 0.3.
            self.carbon_near = os.environ.get("CARBON_NEAR", "0") == "1"
            if self.carbon_near:
                self.near_logit = nn.Parameter(torch.tensor(-0.85))
            self.near2 = os.environ.get("CARBON_NEAR", "0") == "2"   # v22 (Carbon a6): separate low-rank near channel gated by familiarity
            if self.near2:
                self.near_logit = nn.Parameter(torch.tensor(-0.85))
                self.near_A = nn.Linear(d_mem, 64, bias=False, dtype=torch.float32)
                self.near_B = nn.Linear(64, d_model, bias=False, dtype=torch.float32)
                nn.init.zeros_(self.near_B.weight)
        elif self.abstain == "gate":
            self.conf_gate = nn.Linear(5, 1, bias=False, dtype=torch.float32)
            nn.init.zeros_(self.conf_gate.weight)               # starts exactly as before
        # v19 (2026-12-03): SEMANTIC WRITE. The told message is first run through Qwen to a deep layer (SEM_LAYER, ~21)
        # in the same forward; the L18 write is DEFERRED to the end of that forward, and its key/value inputs get zero-init
        # residual adapters from the deep states: key += W_k22(topic pool over the preceding context), value += W_v22(forward
        # pool over the value span t..t+5, so a multi-token value like "March 14th" is bound as one unit). Fixed size, in-layer.
        #   SEM_WRITE=single : key from the deep state of token t-1 (Claude)     SEM_WRITE=pool : learned attention pool over
        #   t-24..t-1 (Gemini Carbon).  SEM_RLS=1: Carbon's ridge (recursive least squares) memory instead of Muon.
        self.sem = os.environ.get("SEM_WRITE", "")
        self.rls = os.environ.get("SEM_RLS", "0") == "1"
        self._pending = None
        if self.sem:
            self.sem_norm = nn.RMSNorm(d_model, dtype=torch.float32)
            self.W_k22 = nn.Linear(d_model, d_model, bias=False, dtype=torch.float32)
            self.W_v22 = nn.Linear(d_model, d_model, bias=False, dtype=torch.float32)
            nn.init.zeros_(self.W_k22.weight); nn.init.zeros_(self.W_v22.weight)
            self.v_score = nn.Linear(d_model, 1, dtype=torch.float32)
            nn.init.zeros_(self.v_score.weight); nn.init.zeros_(self.v_score.bias)
            if self.sem == "pool":
                self.k_score = nn.Linear(d_model, 1, dtype=torch.float32)
                nn.init.zeros_(self.k_score.weight); nn.init.zeros_(self.k_score.bias)
        if self.rls:
            # v21 (Carbon a5): with SEM the forward never writes G_fam, so carbon familiarity reads G_rls instead
            self.register_buffer("G_rls", torch.zeros(self.d_key, self.d_key, dtype=torch.float32))
            self.rls_lam = float(os.environ.get("RLS_LAM", 1.0))
            self.rls_gain = nn.Parameter(torch.tensor(0.0))     # log gain on the ridge read (scale vs. the Muon-trained fast_out)
            if os.environ.get("RLS_ZCA", "0") == "1":
                self.register_buffer("rls_mu_k", torch.zeros(self.d_key, dtype=torch.float32))
                self.register_buffer("rls_mu_q", torch.zeros(self.d_key, dtype=torch.float32))
                self.register_buffer("rls_W", torch.eye(self.d_key, dtype=torch.float32))

    # ------------------------------------------------------------------ feature maps
    def _feat(self, x: torch.Tensor, query: bool) -> torch.Tensor:
        """Key/query features. Atlas polynomial map: [k, vec(k2 k2^T)] (degree-2 kernel) when poly_dim > 0.
        Multi-head: each head's slice of the key is normalised on its own."""
        base = (self.Wq if query else self.Wk)(x)
        if self.poly_dim <= 0:
            f = F.normalize(base, dim=-1)
        else:
            p = F.normalize((self.Wq2 if query else self.Wk2)(x), dim=-1)
            outer = (p.unsqueeze(-1) * p.unsqueeze(-2)).flatten(-2)
            f = F.normalize(torch.cat([F.normalize(base, dim=-1), outer], dim=-1), dim=-1)
        if self.mem_heads > 1:
            H, ck = self.mem_heads, self.d_key // self.mem_heads
            main = f[..., :H * ck].reshape(*f.shape[:-1], H, ck)
            f = torch.cat([(F.normalize(main, dim=-1) / H ** 0.5).flatten(-2), f[..., H * ck:]], dim=-1)
        if hasattr(self, "rls_W"):
            mu = self.rls_mu_q if query else self.rls_mu_k
            f = F.normalize((f.float() - mu) @ self.rls_W, dim=-1).to(f.dtype)
        return f

    @staticmethod
    def _pool(x: torch.Tensor, score: torch.Tensor, lo: int, hi: int, pos: torch.Tensor | None = None) -> torch.Tensor:
        """Causal attention pooling: out[t] = softmax-weighted mean of x[t-lo .. t-hi] (hi=0 includes t).
        x (B,T,d), score (B,T,1). Positions before the sequence start are masked."""
        B, T, d = x.shape
        W = lo - hi + 1
        xp = F.pad(x, (0, 0, lo, 0))                       # (B, T+lo, d)
        sp = F.pad(score.squeeze(-1), (lo, 0), value=float("-inf"))
        idx = torch.arange(T, device=x.device)[:, None] + torch.arange(W, device=x.device)[None, :]  # (T, W)
        xw = xp[:, idx]                                    # (B, T, W, d) window t-lo .. t-hi
        sw = sp[:, idx]                                    # (B, T, W)
        if pos is not None:
            sw = sw + pos[None, None, :]
        valid = torch.isfinite(sw).any(-1, keepdim=True)
        a = torch.softmax(torch.where(torch.isfinite(sw), sw, torch.full_like(sw, -1e4)), dim=-1)
        return torch.einsum("btw,btwd->btd", a, xw) * valid

    def _mem_read(self, M: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Apply the fast memory to keys/queries. M (B, d_mem, d_state); q (B, T, d_key) or (B, d_key)."""
        squeeze = q.dim() == 2
        if squeeze:
            q = q[:, None]
        if self.mem_heads > 1:
            M = M * self.head_mask
        M1 = M[..., :self.d_key]
        if getattr(self, "rls", False):   # v19 ridge read: B (G + lam I)^-1 q
            G = self._gfam_grad if (torch.is_grad_enabled() and self._gfam_grad is not None) else self.G_rls.clone()   # f1: clone (reset_memory zero_s it in place)
            A = G + self.rls_lam * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
            Z = torch.linalg.solve(A, q.reshape(-1, q.shape[-1]).T).T.reshape(q.shape)
            h = torch.einsum("bij,btj->bti", M1, Z) * torch.exp(self.rls_gain)
            return h[:, 0] if squeeze else h
        h = torch.einsum("bij,btj->bti", M1, q)
        if self.mem_loops > 0:
            for i in range(self.mem_loops):
                h = h + torch.einsum("bij,btj->bti", self._block(M, i), F.gelu(h))
        return h[:, 0] if squeeze else h

    def _mem_grad(self, M: torch.Tensor, k: torch.Tensor, v: torch.Tensor, wts: torch.Tensor | None = None) -> torch.Tensor:
        """Gradient w.r.t. M of sum_w wts_w ||mem(k_w) - v_w||^2 (Omega rule over a window; analytic backprop through the
        loops, plain tensor ops so the outer loop can differentiate through it).
        k (B, d_key) or (B, W, d_key); v (B, d_mem) or (B, W, d_mem); wts (B, W) or None (= 1)."""
        if self.mem_heads > 1:
            M = M * self.head_mask
        if k.dim() == 2:
            k, v = k[:, None], v[:, None]
        wts = torch.ones(k.shape[:2], device=k.device, dtype=k.dtype) if wts is None else wts
        M1 = M[..., :self.d_key]
        h = torch.einsum("bij,bwj->bwi", M1, k)
        if self.mem_loops <= 0:
            return 2.0 * torch.einsum("bw,bwi,bwj->bij", wts, h - v, k)
        hs = [h]
        for i in range(self.mem_loops):
            h = h + torch.einsum("bij,bwj->bwi", self._block(M, i), F.gelu(h))
            hs.append(h)
        d = 2.0 * (h - v) * wts[..., None]
        gBs = [None] * self.n_blocks
        for i in reversed(range(self.mem_loops)):
            hi, Bi = hs[i], self._block(M, i)
            g = torch.einsum("bwi,bwj->bij", d, F.gelu(hi))
            j = i if self.mem_untied else 0
            gBs[j] = g if gBs[j] is None else gBs[j] + g
            cdf = 0.5 * (1.0 + torch.erf(hi * 0.7071067811865476))
            pdf = torch.exp(-0.5 * hi * hi) * 0.3989422804014327
            d = d + (cdf + hi * pdf) * torch.einsum("bji,bwj->bwi", Bi, d)
        return torch.cat([torch.einsum("bwi,bwj->bij", d, k)] + gBs, dim=-1)

    def _block(self, M: torch.Tensor, i: int) -> torch.Tensor:
        """Residual block i of the deep memory: shared Bl (v7 looped) or its own B_i (v10x untied)."""
        j = i if self.mem_untied else 0
        return M[..., self.d_key + j * self.d_mem:self.d_key + (j + 1) * self.d_mem]

    @staticmethod
    def _newton_schulz(G: torch.Tensor, steps: int) -> torch.Tensor:
        """Muon: approximately orthogonalise a (B, r, c) matrix (r <= c) with quintic Newton-Schulz."""
        a, b, c = 3.4445, -4.7750, 2.0315
        X = G / (G.flatten(1).norm(dim=-1)[:, None, None] + 1e-7)
        for _ in range(steps):
            A = X @ X.transpose(-1, -2)
            X = a * X + (b * A + c * (A @ A)) @ X
        return X

    def _write_span(self, M, S, k, v, gw_pair, theta, eta, alpha, t0: int, t1: int):
        """Tokens t0..t1-1 of the shift-key write loop (pure function of its inputs -> safe to checkpoint)."""
        c = self.omega_window
        for t in range(t0, t1):
            if self.mem_loops > 0:   # v10x: token-level writes into the deep memory (analytic grad through blocks)
                lo = max(0, t - c + 1)
                grad = self._mem_grad(M, k[:, lo:t + 1], v[:, lo:t + 1], gw_pair[:, lo:t + 1, 0] if c > 1 else None) / (t + 1 - lo)
            elif c <= 1:
                err = torch.einsum("bij,bj->bi", M, k[:, t]) - v[:, t]
                grad = 2.0 * torch.einsum("bi,bj->bij", err, k[:, t])
            else:
                # Atlas Omega rule: fit the whole recent window, each token weighted by its own g_write
                lo = max(0, t - c + 1)
                kw, vw = k[:, lo:t + 1], v[:, lo:t + 1]
                gw = gw_pair[:, lo:t + 1, 0]
                err = torch.einsum("bij,bwj->bwi", M, kw) - vw
                grad = 2.0 * torch.einsum("bw,bwi,bwj->bij", gw, err, kw) / kw.shape[1]
            if self.muon:
                # Atlas/Muon: momentum of raw gradients, orthogonalised step scaled by theta
                S = eta[:, t, :, None] * S - grad
                M = (1.0 - alpha[:, t, :, None]) * M + theta[:, t, :, None] * self._newton_schulz(S, self.muon_steps)
            else:
                S = eta[:, t, :, None] * S - theta[:, t, :, None] * grad
                M = (1.0 - alpha[:, t, :, None]) * M + S
            if self.mem_heads > 1:
                M = M * self.head_mask
        return M, S

    def flush_sem(self, Z: torch.Tensor) -> None:
        """v19: perform the deferred write of this forward with deep-layer (Z, (B,T,d)) key/value adapters."""
        pend = self.__dict__.get("_pending")
        self.__dict__["_pending"] = None
        if pend is None:
            return
        x, g_write = pend
        B, T, _ = x.shape
        Zn = self.sem_norm(Z.float())
        idx = torch.arange(T, device=x.device)
        if self.sem == "pool":   # learned attention pool over t-23..t (Carbon); zero-init scores = causal window mean
            win = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - 24)
            sc = self.k_score(Zn)[..., 0][:, None, :].expand(B, T, T).masked_fill(~win[None], float("-inf"))
            kz = torch.einsum("bts,bsd->btd", torch.softmax(sc, -1), Zn)
        else:                    # deep state of the token itself (Claude); used as key of the NEXT pair via shift_key
            kz = Zn
        fwd = (idx[None, :] >= idx[:, None]) & (idx[None, :] < idx[:, None] + 6)   # value span t..t+5
        sv = self.v_score(Zn)[..., 0][:, None, :].expand(B, T, T).masked_fill(~fwd[None], float("-inf"))
        vz = torch.einsum("bts,bsd->btd", torch.softmax(sv, -1), Zn)
        k_in = x + self.W_k22(kz)
        v_in = x + self.W_v22(vz)
        M, S, V, bx, bs = self._current_state(B)
        k = self._feat(k_in, query=False)
        v = self.Wv(v_in)
        if self.shift_key:
            k, v, xg, gw_pair, bx_src = k[:, :-1], v[:, 1:], x[:, 1:], g_write[:, 1:], k_in[:, :-1]
        else:
            xg, gw_pair, bx_src = x, g_write, k_in
        if os.environ.get("SEM_BX", "") == "x":   # v21 (Carbon a5): episodic cues in read-time x space (slot routing at ask uses x)
            bx_src = x[:, :-1] if self.shift_key else x
        Tw = k.shape[1]
        theta = torch.sigmoid(self.gate_lr(xg)) * gw_pair * self.max_lr
        eta = torch.sigmoid(self.gate_mom(xg))
        alpha = torch.sigmoid(self.gate_forget(xg)) * gw_pair * self.max_forget
        if self.rls:   # ridge memory: B = sum w v k^T (in M), G = sum w k k^T; both decay like M
            w_t = (theta / max(self.max_lr, 1e-8))[..., 0]
            keep = torch.exp(torch.log1p(-alpha[..., 0].clamp(max=0.999)).sum(-1))[:, None, None]
            if os.environ.get("FAST_PROBE"):   # a12/f2 diagnostic only: keys, values, weights, and this call's decay of older writes
                self.__dict__.setdefault("_probe_kv", []).append((k.detach()[0], v.detach()[0], w_t.detach()[0], float(keep.mean())))
            G = self._gfam_grad if (torch.is_grad_enabled() and self._gfam_grad is not None) else self.G_rls.clone()   # f1: clone (reset_memory zero_s it in place)
            M1 = M[..., :self.d_key] * keep + torch.einsum("bt,bti,btj->bij", w_t, v, k)
            M = torch.cat([M1, M[..., self.d_key:]], -1) if M.shape[-1] > self.d_key else M1
            G_new = G * keep.mean() + torch.einsum("bt,bti,btj->ij", w_t, k, k) / max(1, B)
            if torch.is_grad_enabled() and self.keep_grad_state:
                self.__dict__["_gfam_grad"] = G_new
            elif not torch.is_grad_enabled() and B == 1:
                self.G_rls.copy_(G_new.detach())
        else:
            ck = int(os.environ.get("MEM_CKPT", "0"))
            for _ in range(self.inner_steps):
                if ck > 0 and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    for t0 in range(0, Tw, ck):
                        M, S = checkpoint(self._write_span, M, S, k, v, gw_pair, theta, eta, alpha, t0, min(Tw, t0 + ck),
                                          use_reentrant=False)
                else:
                    M, S = self._write_span(M, S, k, v, gw_pair, theta, eta, alpha, 0, Tw)
        all_x = torch.cat([bx, bx_src.reshape(-1, self.d_model)], dim=0)
        rank_s = (theta / max(self.max_lr, 1e-8))[..., :1].reshape(-1) if os.environ.get("EP_RANK", "") == "lr" else gw_pair.reshape(-1)   # v23 (Carbon a11)
        all_s = torch.cat([bs, rank_s], dim=0)
        top = all_s.topk(min(self.n_buffer, all_s.numel())).indices
        bx, bs = all_x[top], all_s[top]
        if torch.is_grad_enabled():
            self.last_x_in = k_in            # recs/KALIGN: key-side inputs of the pairs actually written
        if torch.is_grad_enabled() or B == 1:
            self._commit_state(M, S, V, bx, bs)

    # ------------------------------------------------------------------ state helpers
    def _current_state(self, B: int) -> tuple[torch.Tensor, ...]:
        if torch.is_grad_enabled() and self._grad_state is not None:
            return self._grad_state
        M = self.M.unsqueeze(0).expand(B, -1, -1).clone()
        S = self.S.unsqueeze(0).expand(B, -1, -1).clone()
        return M, S, self.slot_values.clone(), self.ep_x.clone(), self.ep_s.clone()

    def _commit_state(self, M, S, V, bx, bs) -> None:
        if torch.is_grad_enabled() and self.keep_grad_state:
            self._grad_state = (M, S, V, bx, bs)
        elif not torch.is_grad_enabled():
            self.M.copy_(M[0].detach())
            self.S.copy_(S[0].detach())
            self.slot_values.copy_(V.detach())
            self.ep_x.copy_(bx.detach())
            self.ep_s.copy_(bs.detach())

    # ---- v5: extra memory layers at other depths ("peers") follow the primary layer's controls
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name == "_grad_state" and value is None:      # v20b (Bug 4): drop the familiarity graph with the memory graph
            self.__dict__["_gfam_grad"] = None
        if name in ("online_update", "keep_grad_state") or (name == "_grad_state" and value is None):
            for p in self.__dict__.get("peers", ()):
                setattr(p, name, value)

    @torch.no_grad()
    def reset_memory(self) -> None:
        for p in self.__dict__.get("peers", ()):
            p.reset_memory()
        self._reset_own()

    @torch.no_grad()
    def _reset_own(self) -> None:
        """Wipe all personal memories (medium, long, episodic buffer) while keeping learned skills."""
        self.__dict__["_conf_peak"] = None
        self.__dict__["_sc_cache"] = None
        self.M.zero_()
        self.S.zero_()
        self.slot_values.zero_()
        self.expert_strength.fill_(1.0)
        self.ep_x.zero_()
        self.ep_s.fill_(-1.0)
        if self.abstain == "carbon":
            self.G_fam.zero_()
        if getattr(self, "rls", False):
            self.G_rls.zero_()
        self.__dict__["_pending"] = None
        self.__dict__["_gfam_grad"] = None
        self._grad_state = None

    @torch.no_grad()
    def forget(self, days: float, fast_rate: float = 0.05, slow_rate: float = 0.02) -> None:
        """Multi-timescale Ebbinghaus decay: medium M fades faster than long-term slots."""
        for p in self.__dict__.get("peers", ()):
            p.forget(days, fast_rate, slow_rate)
        d = max(0.0, float(days))
        self.M.mul_(math.exp(-fast_rate * d))
        if self.abstain == "carbon":
            self.G_fam.mul_(math.exp(-fast_rate * d))
        if getattr(self, "rls", False):
            self.G_rls.mul_(math.exp(-fast_rate * d))
        self.S.zero_()
        self.expert_strength.mul_(math.exp(-slow_rate * d))

    # ------------------------------------------------------------------ consolidation
    def consolidate(self) -> dict:
        for p in self.__dict__.get("peers", ()):
            p._consolidate_own()
        return self._consolidate_own()

    def _slot_conv(self, x: torch.Tensor) -> torch.Tensor:
        """v25: causal depthwise conv (zero-init residual). Keeps a (k-1)-token cache so T=1 decode equals full prefill."""
        k = self.slot_conv
        prev = self.__dict__.get("_sc_cache")
        B, T, D = x.shape
        if prev is None or prev.shape[0] != B or T > 1:
            prev = x.new_zeros(B, k - 1, D)
        xx = torch.cat([prev.to(x.dtype), x], dim=1)                         # (B, k-1+T, D)
        self.__dict__["_sc_cache"] = xx[:, -(k - 1):].detach()
        win = xx.unfold(1, k, 1)                                             # (B, T, D, k)
        return x + (win * self.sc_w.to(x.dtype)).sum(-1)

    def _route_logits(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "slot_mu"):
            return self.router(F.normalize(x - self.slot_mu.to(x.dtype), dim=-1))
        return self.router(x)

    def _slot_qn(self, x: torch.Tensor) -> torch.Tensor:
        """normalised slot-address query (v24: + learned residual projection; v25: + causal conv; v2: + slot_mu centering)."""
        if hasattr(self, "slot_mu"):
            x = x - self.slot_mu.to(x.dtype)
        if getattr(self, "slot_conv", 0) > 1 and x.dim() == 3:
            x = self._slot_conv(x)
        if getattr(self, "slot_attn", 0) > 0:
            x = x + self.sq_B(self.sq_A(x))
        return F.normalize(x, dim=-1)

    def _slot_kn(self) -> torch.Tensor:
        """normalised slot keys (E, Sn, D) (v24: + learned residual projection)."""
        k = self.slot_keys
        if getattr(self, "slot_attn", 0) > 0:
            k = k + self.sk_B(self.sk_A(k))
        return F.normalize(k, dim=-1)

    def _bal_update(self, idx: torch.Tensor) -> None:
        """v23: aux-loss-free load balancing — nudge the routing bias of over/under-used experts (no gradient)."""
        if not (hasattr(self, "router_bias") and torch.is_grad_enabled()):
            return
        with torch.no_grad():
            E = self.router_bias.numel()
            frac = torch.bincount(idx.reshape(-1), minlength=E).float()
            self.router_bias.add_(float(os.environ.get("ROUTER_BAL_LR", 5e-3)) * (1.0 / E - frac / frac.sum().clamp(min=1.0)).sign())

    def _consolidate_ls(self) -> dict:
        """v23 (Carbon a8): least-squares slot consolidation. Find the slot update dV so that the SAME sharp read
        (top-k slots, centred Softmax1) of every buffered cue returns its target value: min ||C^1/2 (A(V0+dV) - Y)||^2 + lam||dV||^2,
        solved in the dual (N x N, N <= n_buffer), differentiable. Slots no cue reads stay untouched."""
        M, S, V, bx, bs = self._current_state(1)
        mask = bs >= 0
        if not mask.any():
            return {"consolidated": 0}
        x = bx[mask].float()
        bs_m = bs[mask].clamp(min=0.0)
        _ep_cap = int(os.environ.get("EP_CONSOL_TOPK", "0"))
        if _ep_cap > 0 and x.shape[0] > _ep_cap:
            _keep = bs_m.topk(_ep_cap).indices
            x = x[_keep]
            bs_m = bs_m[_keep]
        q = self._feat(x, query=True)
        recall = self.fast_out(self._mem_read(M[:1], q[None])[0])
        target_y = (self.slot_val_proj(x) + recall).float()
        if self.slot_val_dim < self.d_model:
            target_y = self.slot_val_down(target_y)
        c = torch.sigmoid(self.gate_consol(x)).squeeze(-1).float() * bs_m
        self.last_consol_gate = c
        E, Sn, Dv = V.shape
        Vf = V.float().reshape(E * Sn, Dv)
        r_logits = self._route_logits(x)
        rb = self.router_bias if hasattr(self, "router_bias") else 0.0
        top_exp = (r_logits.detach() + rb).topk(min(self.k_experts, E), dim=-1)
        w_exp = F.softmax(r_logits.gather(-1, top_exp.indices), dim=-1)
        self._bal_update(top_exp.indices)
        keys_norm, x_norm = self._slot_kn().float(), self._slot_qn(x).float()
        tk = min(int(os.environ.get("SLOT_WRITE_TOPK", os.environ.get("SLOT_TOPK", 2))), Sn)
        tau, temp = float(os.environ.get("SLOT_TAU", 0.25)), float(os.environ.get("SLOT_TEMP", 15.0))
        A = torch.zeros(x.shape[0], E * Sn, device=x.device, dtype=torch.float32)
        for j in range(top_exp.indices.shape[1]):
            ej = top_exp.indices[:, j]
            wj = w_exp[:, j:j + 1] * self.expert_strength[ej][:, None]
            with torch.no_grad():
                top_idx = torch.empty(x_norm.shape[0], tk, device=x_norm.device, dtype=torch.long)
                for e_ in ej.unique().tolist():
                    m_e = ej == e_
                    top_idx[m_e] = (x_norm[m_e] @ keys_norm[e_].T).topk(tk, dim=-1).indices
            ts_vals = (x_norm.unsqueeze(1) * keys_norm[ej[:, None], top_idx]).sum(dim=-1)
            z = (ts_vals - tau) * temp
            zm = z.max(-1, keepdim=True).values.clamp(min=0.0)
            ez = torch.exp(z - zm)
            ws = ez / (torch.exp(-zm) + ez.sum(-1, keepdim=True))
            A = A.scatter_add(1, ej[:, None] * Sn + top_idx, wj * ws)
        act = (A.abs().sum(0) > 1e-7).nonzero().squeeze(-1)
        V_new = V
        if act.numel() > 0:
            Aa, V0 = A[:, act], Vf[act]
            sq = c.clamp(min=1e-6).sqrt()[:, None]
            Aw, res = sq * Aa, sq * (target_y - Aa @ V0)
            Aw, res = Aw.float(), res.float()
            G = Aw @ Aw.T + float(os.environ.get("SLOT_LS_LAM", 0.15)) * torch.eye(x.shape[0], device=x.device, dtype=torch.float32)
            dV = Aw.T @ torch.linalg.solve(G, res)
            V_new = Vf.index_add(0, act, dV).to(V.dtype).reshape(E, Sn, Dv)
            if os.environ.get("STRENGTH_REFRESH", "0") == "1" and not torch.is_grad_enabled():
                self.expert_strength[(act // Sn).unique()] = 1.0
        self._commit_state(M, S, V_new, torch.zeros_like(bx), torch.full_like(bs, -1.0))
        return {"consolidated": int(mask.sum().item()), "consol_gate_mean": float(c.mean().item()), "ls_active": int(act.numel())}

    def _consolidate_own(self) -> dict:
        """
        End-of-session consolidation (medium -> long), forward-only:
          1. replay buffered salient tokens as cues into M  -> what M recalls for them
          2. gate_consol (neural) x salience decides how strongly each one is kept
          3. write into the slot whose key best matches the cue (the slot that later reads will hit)
          4. clear the episodic buffer
        Differentiable when called inside outer-loop training (keep_grad_state=True).
        """
        if os.environ.get("SLOT_LS", "0") == "1":
            return self._consolidate_ls()
        M, S, V, bx, bs = self._current_state(1)
        valid = (bs >= 0).float()
        if valid.sum() == 0:
            return {"consolidated": 0}

        x = bx  # (N, d_model), already in_norm'ed
        q = self._feat(x, query=True)
        recall = self.fast_out(self._mem_read(M[:1], q[None])[0])  # (N, d_model)
        value = self.slot_val_proj(x) + recall
        if self.slot_val_dim < self.d_model:
            value = self.slot_val_down(value)

        c = torch.sigmoid(self.gate_consol(x)).squeeze(-1) * bs.clamp(min=0.0) * valid  # (N,)
        self.last_consol_gate = c

        E, Sn, Dv = V.shape
        r_lg = self._route_logits(x)
        exp_idx = (r_lg.detach() + self.router_bias if hasattr(self, "router_bias") else r_lg).argmax(dim=-1)  # (N,)
        self._bal_update(exp_idx[valid > 0])   # review: count only real buffered cues, not empty buffer rows
        keys_norm = self._slot_kn()
        sims = torch.einsum("nd,esd->nes", self._slot_qn(x), keys_norm)  # (N, E, Sn)
        slot_idx = sims[torch.arange(x.shape[0], device=x.device), exp_idx].argmax(dim=-1)
        flat = exp_idx * Sn + slot_idx  # (N,)

        w_sum = torch.zeros(E * Sn, device=x.device, dtype=x.dtype).index_add(0, flat, c)
        v_sum = torch.zeros(E * Sn, Dv, device=x.device, dtype=x.dtype).index_add(0, flat, c[:, None] * value)
        rate = w_sum.clamp(max=1.0)[:, None]
        target = v_sum / w_sum.clamp(min=1e-6)[:, None]
        V_new = ((1.0 - rate) * V.reshape(E * Sn, Dv) + rate * target).reshape(E, Sn, Dv)
        if os.environ.get("STRENGTH_REFRESH", "0") == "1" and not torch.is_grad_enabled() and (w_sum > 1e-6).any():
            self.expert_strength[((w_sum > 1e-6).nonzero(as_tuple=False).squeeze(-1) // Sn).unique()] = 1.0

        empty_x = torch.zeros_like(bx)
        empty_s = torch.full_like(bs, -1.0)
        self._commit_state(M, S, V_new, empty_x, empty_s)
        return {"consolidated": int(valid.sum().item()), "consol_gate_mean": float((c.sum() / valid.sum()).item())}

    # ------------------------------------------------------------------ forward
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        orig_dtype = h.dtype
        B, T, _ = h.shape
        x = self.in_norm(h.float())

        g_read = torch.sigmoid(self.gate_read(x))    # (B, T, 1)
        g_write = torch.sigmoid(self.gate_write(x))  # (B, T, 1) - pure neural architecture gate
        if T > 1 or self.last_gate is None:
            self.last_gate = g_read
            self.last_write_gate = g_write

        # Only write during input prefill (T > 1)
        do_write = self.online_update and (T > 1)
        if do_write and self.sem and not self.fact_write:   # v19: write after the deep layers have seen the message
            self.__dict__["_pending"] = (x, g_write)
            do_write = False

        M, S, V, bx, bs = self._current_state(B)

        # ---------- Medium-term: associative memory (M, S) ----------
        k = self._feat(x, query=False)
        q = self._feat(x, query=True)
        v = self.Wv(x)

        # 1) Read from incoming memory first (prevents intra-turn teacher-forcing leakage)
        h_read = self._mem_read(M, q)                  # (B, T, d_mem)
        y_fast = self.fast_out(h_read)  # (B, T, d_model)
        conf = None
        if self.abstain:
            M1 = M[..., :self.d_key]
            q_hat = F.normalize(self.Wq(x), dim=-1)                                   # (B, T, d_mem)
            c1 = torch.log(y_fast.norm(dim=-1, keepdim=True) + 1e-4)
            c2 = h_read.norm(dim=-1, keepdim=True) / (M1.flatten(1).norm(dim=-1)[:, None, None] / math.sqrt(self.d_mem) + 1e-4)
            if self.abstain == "carbon" and getattr(self, "rls", False):   # v21: ridge familiarity in the RLS key space
                G = self._gfam_grad if (torch.is_grad_enabled() and self._gfam_grad is not None) else self.G_rls.clone()
                qn2 = q.pow(2).sum(-1, keepdim=True).clamp(min=1e-6)
                A = G + self.rls_lam * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
                Z = torch.linalg.solve(A, q.reshape(-1, q.shape[-1]).T).T.reshape_as(q)
                c3 = 1.0 - self.rls_lam * (q * Z).sum(-1, keepdim=True) / qn2
                c4 = torch.einsum("bti,ij,btj->bt", q, G, q)[..., None] / (qn2 * (torch.diagonal(G).sum() + 1e-4))
                if os.environ.get("CONF_NINV", "0") == "1":   # v22 (Carbon a6): fact-count-invariant c2/c4 (RLS read is already O(1))
                    qGq = torch.einsum("bti,ij,btj->bt", q, G, q)[..., None]
                    c4 = qGq / (qGq + self.rls_lam * qn2)
                    c2 = torch.tanh(0.5 * h_read.norm(dim=-1, keepdim=True)) * 4.0
            elif self.abstain == "carbon":
                G = self._gfam_grad if (torch.is_grad_enabled() and self._gfam_grad is not None) else self.G_fam.clone()
                A = G + self.fam_lam * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
                Z = torch.linalg.solve(A, q_hat.reshape(-1, q_hat.shape[-1]).T).T.reshape_as(q_hat)
                c3 = 1.0 - self.fam_lam * (q_hat * Z).sum(-1, keepdim=True)            # ridge familiarity in [0,1)
                c4 = torch.einsum("bti,ij,btj->bt", q_hat, G, q_hat)[..., None] / (torch.diagonal(G).sum() + 1e-4)
            else:   # no Gram state: energy fraction of the normalised query in M1
                c3 = None
                c4 = h_read.pow(2).sum(-1, keepdim=True) / (M1.flatten(1).pow(2).sum(-1)[:, None, None] + 1e-4)
            conf = [c1, c2, c3, c4]

        if torch.is_grad_enabled() and T > 1:
            self.last_y_fast = y_fast
            self.last_x_in = x  # (v4 recall loss) normalised inputs of this forward

        # 2) Multi-step online delta write, controlled 100% by neural g_write
        if do_write and self.fact_write:
            # v6 fact-level write: key from the pooled context BEFORE the object span, value from the span ending at t
            xc = self._pool(x, self.ctx_score(x), self.fact_ctx, 1, self.ctx_pos)      # t-ctx .. t-1
            xv = self._pool(x, self.val_score(x), self.fact_span - 1, 0, self.val_pos)  # t-span+1 .. t
            k, v = self._feat(xc, query=False), self.Wv(xv)
            g_fact = torch.sigmoid(self.gate_fact(x)) * g_write                      # (B, T, 1)
            self.last_fact_gate = g_fact
            xg, gw_pair, bx_src = x, g_fact, xc
            Tw = T
            theta = torch.sigmoid(self.gate_lr(xg)) * gw_pair * self.max_lr
            eta = torch.sigmoid(self.gate_mom(xg))
            alpha = torch.sigmoid(self.gate_forget(xg)) * gw_pair * self.max_forget
            if self.update_rule == "gdn2":   # Gated DeltaNet-2, every gate also scaled by the learned fact gate
                b = torch.sigmoid(self.W_b(xg)) * gw_pair                             # (B, T, d_key)
                wv = torch.sigmoid(self.W_w(xg)) * gw_pair * v                        # (B, T, d_mem)
                g = -torch.exp(self.A_log) * F.softplus(self.W_f(xg)) * gw_pair       # (B, T, d_key) log-decay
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
                else:   # Atlas Omega rule (as v5b): fit the recent window, each pair weighted by its own write gate
                    lo = max(0, t - c + 1)
                    grad = self._mem_grad(M, k[:, lo:t + 1], v[:, lo:t + 1], gw_pair[:, lo:t + 1, 0]) / (t + 1 - lo)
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
            if self.shift_key:
                # pair t: key from token t-1, value / gates from token t (the token being remembered)
                k, v, xg, gw_pair, bx_src = k[:, :-1], v[:, 1:], x[:, 1:], g_write[:, 1:], x[:, :-1]
            else:
                xg, gw_pair, bx_src = x, g_write, x
            Tw = k.shape[1]
            theta = torch.sigmoid(self.gate_lr(xg)) * gw_pair * self.max_lr
            eta = torch.sigmoid(self.gate_mom(xg))
            alpha = torch.sigmoid(self.gate_forget(xg)) * gw_pair * self.max_forget
            c = self.omega_window
            ck = int(os.environ.get("MEM_CKPT", "0"))   # v20b: activation checkpointing of the token write loop (T4 16GB)
            for _ in range(self.inner_steps):
                if ck > 0 and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    for t0 in range(0, Tw, ck):
                        M, S = checkpoint(self._write_span, M, S, k, v, gw_pair, theta, eta, alpha, t0, min(Tw, t0 + ck),
                                          use_reentrant=False)
                else:
                    M, S = self._write_span(M, S, k, v, gw_pair, theta, eta, alpha, 0, Tw)

            # 3) Episodic buffer: keep the n_buffer most salient tokens (ranked by neural g_write)
            # (shift_key: the cue stored is the context token t-1, scored by the salience of token t)
            all_x = torch.cat([bx, bx_src.reshape(-1, self.d_model)], dim=0)
            all_s = torch.cat([bs, gw_pair.reshape(-1)], dim=0)
            top = all_s.topk(min(self.n_buffer, all_s.numel())).indices
            bx, bs = all_x[top], all_s[top]
            if self.abstain == "carbon":   # v20: fixed-size key-Gram (1 MB) for ridge familiarity, same gates as M
                k_src = x[:, :-1] if self.shift_key else x
                kh = F.normalize(self.Wk(k_src), dim=-1)                        # (B, Tw, d_mem)
                # v20b (Bug 4): same effective write strength as M (theta without the global max_lr scale) and the
                # same forgetting (product of (1-alpha) over the message), so tr(G) does not inflate on filler
                w_t = (theta / max(self.max_lr, 1e-8))[..., 0]                  # (B, Tw)
                keep = torch.exp(torch.log1p(-alpha[..., 0].clamp(max=0.999)).sum(-1)).mean()
                G_new = G * keep + torch.einsum("bt,bti,btj->ij", w_t, kh, kh) / max(1, B)
                if torch.is_grad_enabled() and self.keep_grad_state:
                    self.__dict__["_gfam_grad"] = G_new
                elif not torch.is_grad_enabled() and B == 1:
                    self.G_fam.copy_(G_new.detach())

        # ---------- Long-term: routed slot read (softmax attention over slots) ----------
        r_logits = self._route_logits(x)
        if hasattr(self, "router_bias"):   # v23: select with the balancing bias, weight with the unbiased logits
            top_exp = (r_logits.detach() + self.router_bias).topk(min(self.k_experts, self.n_experts), dim=-1)
            w_exp = F.softmax(r_logits.gather(-1, top_exp.indices), dim=-1)
        else:
            top_exp = r_logits.topk(min(self.k_experts, self.n_experts), dim=-1)
            w_exp = F.softmax(top_exp.values, dim=-1)

        keys_norm = self._slot_kn()
        x_norm = self._slot_qn(x)
        if torch.is_grad_enabled() and T > 1:
            self.last_slot_qn = x_norm   # v24: for SLOT_NEG (never-told queries pushed away from written slot keys)
        y_med = torch.zeros_like(x)
        c5 = None
        if self.abstain:
            kn_flat = keys_norm.reshape(-1, self.d_model)
            if os.environ.get("SLOT_CONF", "0") == "1":   # v23s (Carbon a11): only WRITTEN slots in the ROUTED experts count as a match
                with torch.no_grad():
                    Vb = V if V.dim() == 3 else V[0]
                    has_v = (Vb.norm(dim=-1) > 1e-6)                                         # (E, Sn)
                    routed = F.one_hot(top_exp.indices, self.n_experts).sum(-2).bool()        # (B, T, E)
                    ok_flat = (routed[..., None] & has_v[None, None]).flatten(2)              # (B, T, E*Sn)
                    any_ok = ok_flat.any(dim=-1, keepdim=True)
                    s5_ng = torch.matmul(x_norm, kn_flat.T).masked_fill(~ok_flat, -2.0)
                    if os.environ.get("SLOT_CONF_MARGIN", "0") == "1":
                        _km = min(8, kn_flat.shape[0])
                        topm_idx = s5_ng.topk(_km, dim=-1).indices                           # (B, T, km)
                        topm_ok = ok_flat.gather(-1, topm_idx)                               # (B, T, km)
                    else:
                        max_idx5 = s5_ng.argmax(dim=-1)
                if os.environ.get("SLOT_CONF_MARGIN", "0") == "1":
                    topm_vals = (x_norm.unsqueeze(-2) * kn_flat[topm_idx]).sum(dim=-1)       # (B, T, km)
                    bg_mask = topm_ok[..., 1:]
                    bg_n = bg_mask.float().sum(dim=-1, keepdim=True)
                    bg_mean = (topm_vals[..., 1:] * bg_mask.float()).sum(dim=-1, keepdim=True) / bg_n.clamp(min=1.0)
                    top1_v = topm_vals[..., :1]
                    # Peak-over-background margin when >=2 written slots exist; raw top1 when only 1 written slot exists
                    c5_m = torch.where(bg_n > 0, ((top1_v - bg_mean) * 4.0).clamp(0.0, 1.0), top1_v.clamp(0.0, 1.0))
                    c5 = torch.where(any_ok, c5_m, torch.zeros_like(c5_m))
                else:
                    c5_raw = (x_norm * kn_flat[max_idx5]).sum(dim=-1, keepdim=True)
                    c5 = torch.where(any_ok & (c5_raw > -1.0), c5_raw, torch.zeros_like(c5_raw))
            else:
                with torch.no_grad():
                    max_idx5 = torch.matmul(x_norm, kn_flat.T).argmax(dim=-1)
                c5 = (x_norm * kn_flat[max_idx5]).sum(dim=-1, keepdim=True)
        for e in range(self.n_experts):
            we = (w_exp * (top_exp.indices == e)).sum(dim=-1, keepdim=True)  # (B, T, 1)
            if not we.any():
                continue
            _tk_r = min(int(os.environ.get("SLOT_TOPK", self.topk)), self.n_slots)
            _mask_empty = os.environ.get("SLOT_MASK_EMPTY", "0") == "1"
            with torch.no_grad():
                sc_ng = torch.matmul(x_norm, keys_norm[e].T)
                if _mask_empty:   # v24 (Carbon a14): empty (never written) slots cannot take a top-k place
                    Ve = V[e] if V.dim() == 3 else V[0, e]
                    has_ve = (Ve.norm(dim=-1) > 1e-6)
                    sc_ng = sc_ng.masked_fill(~has_ve, -2.0)
                top_idx = sc_ng.topk(_tk_r, dim=-1).indices
            top_vals = (x_norm.unsqueeze(-2) * keys_norm[e][top_idx]).sum(dim=-1)
            if _mask_empty:
                top_vals = torch.where(has_ve[top_idx], top_vals, torch.full_like(top_vals, -1.0))
            if os.environ.get("SLOT_PROBE"):   # a7 probe: top slot cosine stats
                self.__dict__.setdefault("_slot_cos", []).append(float(top_vals[..., 0].mean()))
            if self.abstain == "carbon" or "SLOT_TAU" in os.environ or "SLOT_TEMP" in os.environ:   # Softmax1 (a9: also peer layers when sharp read is on)
                z = (top_vals - float(os.environ.get("SLOT_TAU", 0.0))) * float(os.environ.get("SLOT_TEMP", 5.0))   # a7: centered/sharp (inference test)
                zm = z.max(-1, keepdim=True).values.clamp(min=0.0)
                ez = torch.exp(z - zm)
                w_s = ez / (torch.exp(-zm) + ez.sum(-1, keepdim=True))
            else:
                w_s = F.softmax(top_vals * 5.0, dim=-1)
            read_e = (w_s.unsqueeze(-1) * V[e][top_idx]).sum(dim=-2)
            if self.slot_val_dim < self.d_model:
                read_e = self.slot_val_up(read_e)
            y_med = y_med + we * self.expert_strength[e] * read_e

        if do_write or (torch.is_grad_enabled() and self.keep_grad_state):
            if B == 1 or torch.is_grad_enabled():
                self._commit_state(M, S, V, bx, bs)

        # ---------- Normalized residual + per-token read gate (100% neural) ----------
        if torch.is_grad_enabled() and T > 1:
            self.last_y_med = y_med   # v23: direct read loss on the slot path
        if os.environ.get("LAYER_PROBE") and T > 1:   # f3 all-layer probe (diagnostic only): last-position reads
            self.__dict__["_lp"] = {"y_fast": y_fast[0, -1].detach().float(), "y_med": y_med[0, -1].detach().float(),
                                    "g_read": float(g_read[0, -1, 0])}
        if os.environ.get("SLOT_PROBE") and T > 1:
            self.__dict__.setdefault("_ynorm", []).append((float(y_fast[0, -1].norm()), float(y_med[0, -1].norm())))
        mem_raw = y_fast + (torch.zeros_like(y_med) if os.environ.get("SLOT_OFF") == "1" else y_med)   # a7 ablation: slot read out of the residual only (abstain feats unchanged)
        if self.abstain:
            c1, c2, c3, c4 = conf
            c6 = torch.log(y_med.norm(dim=-1, keepdim=True) + 1e-4)
            if self.abstain == "carbon" and getattr(self, "conf_feat", "") == "bounded":
                c1, c6 = torch.tanh(0.25 * c1), torch.tanh(0.25 * c6)
                pk = torch.cat([(c2.clamp(max=4.0) * 0.25), c3.clamp(0.0, 1.0), c4.clamp(0.0, 1.0), c5.clamp(-1.0, 1.0)], dim=-1)
                if os.environ.get("CONF_NO_CUMMAX", "0") != "1":   # f4 diagnostic: CONF_NO_CUMMAX=1 = per-token match feats
                    pk = torch.cummax(pk, dim=1).values                          # causal: the answer start sees the question's peak match
                    prev = self.__dict__.get("_conf_peak")
                    if T == 1 and prev is not None and prev.shape[0] == pk.shape[0]:
                        pk = torch.maximum(pk, prev)
                self.__dict__["_conf_peak"] = pk[:, -1:].detach()
                c2, c3, c4, c5 = pk.unbind(-1)
                c2, c3, c4, c5 = c2[..., None], c3[..., None], c4[..., None], c5[..., None]
            feats = torch.cat([c1, c2, c4, c5, c6], dim=-1)                       # (B, T, 5), all pre-norm
            if os.environ.get("FEAT_PROBE"):   # f6 E3 diagnostic: the six abstain features per token (after squash/cummax)
                self.__dict__["_feats"] = torch.cat([c1, c2, c3 if c3 is not None else torch.zeros_like(c1), c4, c5, c6], dim=-1).detach().float()
            if self.abstain == "carbon":
                cx = F.dropout(self.conf_x(x), p=0.3, training=self.training)   # v20b (Bug 5): rely on match signals, not prompt style
                if os.environ.get("CONF_X_OFF", "0") == "1":   # v31 (f6/E3): head reads only the match features, not the prompt style
                    cx = torch.zeros_like(cx)
                logit = self.conf_mlp(torch.cat([cx, feats], dim=-1)) + F.softplus(self.conf_w3) * c3
                if hasattr(self, "conf_w5"):   # v23s: written-slot familiarity drives "found"
                    logit = logit + F.softplus(self.conf_w5) * (c5 - 0.25)
                p_found = torch.sigmoid(logit)
                if os.environ.get("PF_FORCE"):   # diagnostic only (a3 toggle): clamp p_found
                    p_found = torch.full_like(p_found, float(os.environ["PF_FORCE"]))
                self.__dict__["_pf_now"] = p_found.detach()
                hit = self.out_norm(mem_raw) if mem_raw.abs().max() >= 1e-7 else torch.zeros_like(x)
                miss = self.out_norm(self.e_absent.view(1, 1, -1)).expand_as(x)
                if self.carbon_near:
                    miss = miss + torch.sigmoid(self.near_logit) * hit
                if getattr(self, "near2", False) and c3 is not None:
                    miss = miss + torch.sigmoid(self.near_logit + 2.0 * c3) * self.out_norm(self.near_B(self.near_A(h_read)))
                blend = (p_found * hit + (1.0 - p_found) * miss) * self.res_scale.clamp(-1.0, 1.0)
                if self.res_rel:
                    blend = blend * h.float().pow(2).mean(-1, keepdim=True).sqrt().detach()
                out_h = h.float() + g_read * blend
            else:   # Claude "gate": the read gate itself sees how strong the retrieval was
                g_read = torch.sigmoid(self.gate_read(x) + self.conf_gate(feats))
                p_found = g_read
                if T > 1:
                    self.last_gate = g_read
                if mem_raw.abs().max() < 1e-7:
                    mem_normed = torch.zeros_like(x)
                else:
                    mem_normed = self.out_norm(mem_raw) * self.res_scale.clamp(-1.0, 1.0)
                    if self.res_rel:
                        mem_normed = mem_normed * h.float().pow(2).mean(-1, keepdim=True).sqrt().detach()
                out_h = h.float() + g_read * mem_normed
            if T > 1:
                self.last_p_found = p_found
            return out_h.to(orig_dtype)
        if mem_raw.abs().max() < 1e-7:
            mem_normed = torch.zeros_like(x)
        else:
            mem_normed = self.out_norm(mem_raw) * self.res_scale.clamp(-1.0, 1.0)
            if self.res_rel:
                mem_normed = mem_normed * h.float().pow(2).mean(-1, keepdim=True).sqrt().detach()

        out_h = h.float() + g_read * mem_normed
        return out_h.to(orig_dtype)


if __name__ == "__main__":
    layer = NestedMemoryLayer(d_model=64, d_mem=32, n_experts=4, n_slots=16, topk=4, n_buffer=8)
    with torch.no_grad():
        layer(torch.randn(1, 10, 64))
        print("buffer filled:", int((layer.ep_s >= 0).sum()), "M_norm:", round(layer.M.norm().item(), 4))
        print("consolidate:", layer.consolidate())
        print("V_norm after consolidate:", round(layer.slot_values.norm().item(), 4),
              "buffer after:", int((layer.ep_s >= 0).sum()))
    # gradient path: write -> consolidate -> fade M -> read
    layer.reset_memory()
    layer.keep_grad_state = True
    layer(torch.randn(1, 10, 64))
    layer.consolidate()
    M, S, V, bx, bs = layer._grad_state
    layer._grad_state = (M * 0.0, S * 0.0, V, bx, bs)  # M fully faded -> answer must come from slots
    y = layer(torch.randn(1, 6, 64))
    y.sum().backward()
    print("grad gate_consol:", round(layer.gate_consol.weight.grad.abs().sum().item(), 4),
          "grad gate_write:", round(layer.gate_write.weight.grad.abs().sum().item(), 4))
