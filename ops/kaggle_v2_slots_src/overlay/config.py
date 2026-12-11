from dataclasses import dataclass
import torch


def get_default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ProjectConfig:
    base_model: str = "Qwen/Qwen3.5-0.8B"
    device: str = get_default_device()
    dtype: torch.dtype = torch.float32

    # Memory placement (~3/4 of transformer layers -> Layer 18 of 24)
    mem_after_layer_ratio: float = 0.75

    # GatedSlotMemory / LifeMemoryMoE defaults
    n_experts: int = 8
    n_slots: int = 2048
    topk_slots: int = 16
    k_experts: int = 2

    # Sleep consolidation & forgetting defaults
    decay_per_day: float = 0.03
    retire_below: float = 0.05
    lam_kl: float = 1.0
    lam_gate: float = 0.5
    lr: float = 1e-4

    # NestedMemoryLayer options (defaults = Titans-style baseline; see Model/nested_memory.py)
    mem_d_mem: int = 256           # width of the linear associative memory M (d_mem x d_key)
    mem_inner_steps: int = 4
    mem_poly_dim: int = 0          # Atlas polynomial feature map (0 = off)
    mem_omega_window: int = 1      # Atlas Omega rule window (1 = off)
    mem_muon: bool = False         # Atlas Muon / Newton-Schulz update
    mem_shift_key: bool = False    # v3: key from token t-1 -> value of token t (retrieval of what followed)
    mem_res_rel: bool = False      # v3: memory injection scaled by the residual stream RMS
    mem_fact_write: bool = False   # v6: fact-level writes (pooled context key -> pooled object value, learned fact gate)
    mem_loops: int = 0             # v7: deep looped memory (one fast residual block reused this many rounds)
    mem_untied: bool = False       # v10x: the mem_loops blocks are different (hourglass: narrow d_mem, deep memory)
    mem_update_rule: str = "atlas" # "atlas" (Muon delta rule) or "gdn2" (Gated DeltaNet-2 decoupled erase/write)
    mem_heads: int = 1             # v9: multi-head M (block-diagonal heads, per-head key normalisation)
    mem_extra_layers: tuple = ()   # v5: additional memory layers injected after these decoder layers
    mem_key_center: bool = False   # v11c: causal running-mean centering of key/query before normalisation (Model/keyfix_memory.py)
    mem_key_center_mode: str = "base"  # "base" (d_mem, = centering the layer input through Wk) | "base_poly" | "feat"
    mem_key_center_ema: float = 0.0    # 0 = exact cumulative mean of earlier tokens; (0,1) = causal EMA
    think_recall: bool = False     # v5c_think: answer = <think>\n{what the user told me}\n</think>\n\n{answer}
