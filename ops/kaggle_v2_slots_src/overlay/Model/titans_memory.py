from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralMemoryLayer(nn.Module):
    """
    Pure Titans Internal Neural Memory Layer (NO Sleep Consolidation):
    - Keeps all parameters & internal buffers (M, S) in float32 for precision.
    - Updates M and S online during the forward pass (Test-Time Memorization).
    - During outer-loop training, learns Wk, Wv, Wq, out, gates, and mix across lives,
      then resets M=0, S=0 before deployment so each new user starts fresh.
    """

    def __init__(
        self,
        d_model: int,
        d_mem: int = 256,
        max_lr: float = 0.8,
        max_forget: float = 0.05,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.max_lr = max_lr
        self.max_forget = max_forget

        self.norm = nn.RMSNorm(d_model, dtype=torch.float32)
        self.Wk = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.Wv = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.Wq = nn.Linear(d_model, d_mem, bias=False, dtype=torch.float32)
        self.out = nn.Linear(d_mem, d_model, bias=False, dtype=torch.float32)

        self.gate_lr = nn.Linear(d_model, 1, dtype=torch.float32)
        self.gate_mom = nn.Linear(d_model, 1, dtype=torch.float32)
        self.gate_forget = nn.Linear(d_model, 1, dtype=torch.float32)
        self.mix = nn.Parameter(torch.tensor([0.25], dtype=torch.float32))

        self.register_buffer("M", torch.zeros(d_mem, d_mem, dtype=torch.float32))
        self.register_buffer("S", torch.zeros(d_mem, d_mem, dtype=torch.float32))
        self.online_update: bool = True
        self.keep_grad_state: bool = False
        self._grad_state: tuple[torch.Tensor, torch.Tensor] | None = None

    @torch.no_grad()
    def reset_memory(self) -> None:
        self.M.zero_()
        self.S.zero_()
        self._grad_state = None

    @torch.no_grad()
    def forget(self, days: float, rate: float = 0.02) -> None:
        factor = math.exp(-rate * max(0.0, days))
        self.M.mul_(factor)
        self.S.zero_()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        orig_dtype = h.dtype
        B, T, _ = h.shape
        x = self.norm(h.float())

        k = F.normalize(self.Wk(x), dim=-1)
        q = F.normalize(self.Wq(x), dim=-1)
        v = self.Wv(x)

        theta = torch.sigmoid(self.gate_lr(x)) * self.max_lr
        eta = torch.sigmoid(self.gate_mom(x))
        alpha = torch.sigmoid(self.gate_forget(x)) * self.max_forget

        if torch.is_grad_enabled() and self._grad_state is not None:
            M, S = self._grad_state
        else:
            M = self.M.unsqueeze(0).expand(B, -1, -1).clone()
            S = self.S.unsqueeze(0).expand(B, -1, -1).clone()

        reads = []
        for t in range(T):
            y_t = torch.einsum("bij,bj->bi", M, q[:, t])
            reads.append(y_t)

            if self.online_update:
                err = torch.einsum("bij,bj->bi", M, k[:, t]) - v[:, t]
                grad = 2.0 * torch.einsum("bi,bj->bij", err, k[:, t])
                S = eta[:, t, :, None] * S - theta[:, t, :, None] * grad
                M = (1.0 - alpha[:, t, :, None]) * M + S

        if torch.is_grad_enabled() and self.keep_grad_state:
            self._grad_state = (M, S)

        if self.online_update and not torch.is_grad_enabled() and B == 1:
            self.M.copy_(M[0].detach())
            self.S.copy_(S[0].detach())

        mem_out = self.out(torch.stack(reads, dim=1))
        out_h = h.float() + torch.tanh(self.mix) * mem_out
        return out_h.to(orig_dtype)
