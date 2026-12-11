from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SlotExpert(nn.Module):
    def __init__(self, d: int, n_slots: int, topk: int):
        super().__init__()
        self.topk = topk
        self.keys = nn.Parameter(torch.randn(n_slots, d) * (d ** -0.5))
        self.values = nn.Parameter(torch.zeros(n_slots, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        top = (x @ self.keys.T).topk(min(self.topk, self.keys.size(0)), dim=-1)
        w = F.softmax(top.values, dim=-1)
        return (w.unsqueeze(-1) * self.values[top.indices]).sum(dim=-2)


class LifeMemoryMoE(nn.Module):
    """
    3-level Memory MoE:
      L1: Read gate g = sigmoid(w * h)
      L2: Top-k memory experts (1 expert = 1 period/session)
      L3: Top-k slots inside each selected expert
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        n_slots: int = 2048,
        topk: int = 16,
        k_experts: int = 2,
    ):
        super().__init__()
        self.k_experts = k_experts
        self.norm = nn.RMSNorm(d_model)
        self.gate = nn.Linear(d_model, 1)  # L1
        nn.init.constant_(self.gate.bias, -4.0)
        self.router = nn.Linear(d_model, n_experts, bias=False)  # L2
        self.experts = nn.ModuleList(
            [SlotExpert(d_model, n_slots, topk) for _ in range(n_experts)]
        )
        self.register_buffer("active", torch.zeros(n_experts, dtype=torch.bool))
        self.register_buffer("strength", torch.ones(n_experts))
        self.register_buffer("born_day", torch.zeros(n_experts))
        self.current: int = -1
        self.last_gate: torch.Tensor | None = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        g = torch.sigmoid(self.gate(x))
        self.last_gate = g
        n_act = int(self.active.sum().item())
        if n_act == 0:
            return h

        logits = self.router(x).masked_fill(~self.active, float("-inf"))
        top = logits.topk(min(self.k_experts, n_act), dim=-1)
        w = F.softmax(top.values, dim=-1)  # (B, T, k)
        mem = torch.zeros_like(h)

        for e in torch.nonzero(self.active).flatten().tolist():
            we = (w * (top.indices == e)).sum(dim=-1, keepdim=True)
            if we.any():
                mem = mem + we * self.strength[e] * self.experts[e](x)
        return h + g * mem

    @torch.no_grad()
    def open_new_period(self, today: int) -> int:
        """Activate a free expert (or recycle the weakest one) for a new period."""
        free = torch.nonzero(~self.active).flatten()
        e = int(free[0].item()) if len(free) else int(self.strength.argmin().item())
        nn.init.zeros_(self.experts[e].values)
        self.active[e] = True
        self.strength[e] = 1.0
        self.born_day[e] = float(today)
        self.current = e
        return e

    def trainable_params(self) -> list[nn.Parameter]:
        """Train only the current expert + router + L1 gate."""
        if self.current < 0:
            return [*self.router.parameters(), *self.gate.parameters()]
        return [
            *self.experts[self.current].parameters(),
            *self.router.parameters(),
            *self.gate.parameters(),
        ]

    @torch.no_grad()
    def forget(self, days: float, rate: float = 0.03, retire_below: float = 0.05) -> None:
        old = self.active.clone()
        if self.current >= 0:
            old[self.current] = False
        self.strength[old] *= (1.0 - rate) ** days
        self.active &= ~(old & (self.strength < retire_below))

    @torch.no_grad()
    def merge(self, src: int, dst: int) -> None:
        """Consolidate two experts by strength-weighted averaging."""
        a, b = self.experts[src], self.experts[dst]
        sa, sb = self.strength[src], self.strength[dst]
        b.values.copy_((sa * a.values + sb * b.values) / (sa + sb))
        b.keys.copy_((sa * a.keys + sb * b.keys) / (sa + sb))
        self.strength[dst] = torch.maximum(sa, sb)
        self.active[src] = False


if __name__ == "__main__":
    moe = LifeMemoryMoE(d_model=1024, n_experts=4, n_slots=128, topk=8, k_experts=2)
    e0 = moe.open_new_period(today=1)
    x = torch.randn(2, 10, 1024)
    y = moe(x)
    print(f"LifeMemoryMoE smoke test passed: expert={e0}, input={x.shape}, output={y.shape}")
