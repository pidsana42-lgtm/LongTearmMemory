from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import os
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as _q35
        _q35.chunk_gated_delta_rule = _q35.torch_chunk_gated_delta_rule
        print("[qwen_memory] Tesla T4 (SM<8.0) detected -> using torch_chunk_gated_delta_rule (avoids fla 0.6 Triton 64KB smem crash)", flush=True)
    except Exception as _e:
        print(f"[qwen_memory] T4 fallback note: {_e}", flush=True)

from config import ProjectConfig
from .gated_memory import GatedSlotMemory
from .life_memory_moe import LifeMemoryMoE
from .nested_memory import NestedMemoryLayer
from .keyfix_memory import KeyCenteredNestedMemoryLayer
from .titans_memory import NeuralMemoryLayer


MemoryType = Literal["moe", "slot", "titans", "nested"]



def load_tokenizer(name: str):
    """AutoTokenizer, but fall back to the exact tokenizer.json pipeline if this transformers version
    re-builds the tokenizer differently (transformers 5.15 splits Thai into different tokens than
    tokenizer.json, which the model was trained with -> broken Thai answers)."""
    tok = AutoTokenizer.from_pretrained(name)
    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast
        path = hf_hub_download(name, "tokenizer.json")
        raw = Tokenizer.from_file(path)
        probe = "1 ปีมีกี่เดือน เมืองหลวงของญี่ปุ่น hello"
        if tok(probe, add_special_tokens=False).input_ids != raw.encode(probe, add_special_tokens=False).ids:
            fast = PreTrainedTokenizerFast(tokenizer_file=path, eos_token=tok.eos_token, pad_token=tok.pad_token,
                                           bos_token=tok.bos_token, unk_token=tok.unk_token)
            fast.chat_template = tok.chat_template
            print("[tokenizer] AutoTokenizer differs from tokenizer.json -> using tokenizer.json", flush=True)
            return fast
    except Exception as e:  # offline etc.
        print(f"[tokenizer] check skipped: {e}", flush=True)
    return tok

class QwenMemoryWrapper:
    """
    Wraps a frozen Qwen base model (e.g. Qwen/Qwen3.5-0.8B) and injects a
    LifeMemoryMoE or GatedSlotMemory module via a forward hook at ~1/3 depth.
    """

    def __init__(
        self,
        cfg: Optional[ProjectConfig] = None,
        memory_type: MemoryType = "moe",
    ):
        self.cfg = cfg or ProjectConfig()
        self.memory_type = memory_type

        self.tokenizer = load_tokenizer(self.cfg.base_model)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.cfg.base_model,
            torch_dtype=self.cfg.dtype,
        )

        # Freeze base LLM parameters
        for p in self.model.parameters():
            p.requires_grad = False

        d_model = self.model.config.hidden_size
        n_layers = self.model.config.num_hidden_layers
        self.hook_layer_idx = max(1, int(n_layers * self.cfg.mem_after_layer_ratio))
        _kc_on = bool(getattr(self.cfg, "mem_key_center", False))
        _MemCls = KeyCenteredNestedMemoryLayer if _kc_on else NestedMemoryLayer
        _kc = dict(key_center=True, key_center_mode=getattr(self.cfg, "mem_key_center_mode", "base"),
                   key_center_ema=getattr(self.cfg, "mem_key_center_ema", 0.0)) if _kc_on else {}

        if memory_type == "moe":
            self.memory: nn.Module = LifeMemoryMoE(
                d_model=d_model,
                n_experts=self.cfg.n_experts,
                n_slots=self.cfg.n_slots,
                topk=self.cfg.topk_slots,
                k_experts=self.cfg.k_experts,
            )
        elif memory_type == "titans":
            self.memory = NeuralMemoryLayer(
                d_model=d_model,
                d_mem=256,
            )
        elif memory_type == "nested":
            _l18_sn = int(os.environ.get("L18_SLOTS_PER_EXP", "256"))
            self.memory = _MemCls(
                d_model=d_model,
                d_mem=self.cfg.mem_d_mem,
                n_experts=self.cfg.n_experts,
                n_slots=_l18_sn,
                topk=self.cfg.topk_slots,
                k_experts=self.cfg.k_experts,
                inner_steps=self.cfg.mem_inner_steps,
                poly_dim=self.cfg.mem_poly_dim,
                omega_window=self.cfg.mem_omega_window,
                muon=self.cfg.mem_muon,
                shift_key=self.cfg.mem_shift_key,
                res_rel=self.cfg.mem_res_rel,
                fact_write=getattr(self.cfg, "mem_fact_write", False),
                mem_loops=getattr(self.cfg, "mem_loops", 0),
                mem_untied=getattr(self.cfg, "mem_untied", False),
                update_rule=getattr(self.cfg, "mem_update_rule", "atlas"),
                mem_heads=getattr(self.cfg, "mem_heads", 1),
                **_kc,
            )
        else:
            self.memory = GatedSlotMemory(
                d_model=d_model,
                n_slots=self.cfg.n_slots,
                topk=self.cfg.topk_slots,
            )

        self.model.add_module("memory_layer", self.memory)
        # v5: extra memory layers at other depths (same design, own weights), controlled through the primary
        self.extra_memories: dict[int, nn.Module] = {}
        # v20b (Gemini r2 Bug 3): the found/not-found read path lives on the primary layer (L18) only; L12 would inject
        # [ABSENT] into the residual before L18 forms its query, and only L18 keys are aligned (CTX_KALIGN).
        _ab = os.environ.pop("MEM_ABSTAIN", None) if os.environ.get("MEM_ABSTAIN_ALL", "0") != "1" else None
        _sem = os.environ.pop("SEM_WRITE", None)      # v19: semantic write on the primary (L18) layer only
        _rls = os.environ.pop("SEM_RLS", None)
        _svd_l18 = os.environ.pop("SLOT_VAL_DIM", None) if os.environ.get("SLOT_VAL_L18_ONLY", "1") == "1" else None
        if memory_type == "nested":
            _extra_env = os.environ.get("MEM_EXTRA_LAYERS", "").strip()
            _extra_list = [int(x) for x in _extra_env.split(",") if x.strip()] if _extra_env != "" else list(getattr(self.cfg, "mem_extra_layers", ()) or ())
            if _extra_env == "none":
                _extra_list = []
            for li in _extra_list:
                _ab22 = int(li) == 22 and _ab is not None and os.environ.get("MEM_ABSTAIN_L22", "0") == "1"
                if _ab22:   # v30d: abstain head on L22 too (after L18, so it cannot disturb L18's query)
                    os.environ["MEM_ABSTAIN"] = _ab
                m = _MemCls(
                    d_model=d_model, d_mem=self.cfg.mem_d_mem, n_experts=self.cfg.n_experts,
                    n_slots=int(os.environ.get("PEER_SLOTS_PER_EXP", "256")),
                    topk=self.cfg.topk_slots, k_experts=self.cfg.k_experts, inner_steps=self.cfg.mem_inner_steps,
                    poly_dim=self.cfg.mem_poly_dim, omega_window=self.cfg.mem_omega_window, muon=self.cfg.mem_muon,
                    shift_key=self.cfg.mem_shift_key, res_rel=self.cfg.mem_res_rel,
                    fact_write=getattr(self.cfg, "mem_fact_write", False),
                    mem_loops=getattr(self.cfg, "mem_loops", 0),
                    mem_untied=getattr(self.cfg, "mem_untied", False),
                    update_rule=getattr(self.cfg, "mem_update_rule", "atlas"),
                    mem_heads=getattr(self.cfg, "mem_heads", 1),
                **_kc,
                )
                if _ab22:
                    os.environ.pop("MEM_ABSTAIN", None)
                self.model.add_module(f"memory_layer_{li}", m)
                self.extra_memories[int(li)] = m
            self.memory.__dict__["peers"] = list(self.extra_memories.values())
        if _ab is not None:
            os.environ["MEM_ABSTAIN"] = _ab
        if _sem is not None:
            os.environ["SEM_WRITE"] = _sem
        if _rls is not None:
            os.environ["SEM_RLS"] = _rls
        if _svd_l18 is not None:
            os.environ["SLOT_VAL_DIM"] = _svd_l18
        self.mems = [self.memory] + list(self.extra_memories.values())
        # v30b (Fable f3): refusal adapter on late layers, GATED by L18's miss signal: dh = (1 - p_found_L18) * B A h, B = 0 at init.
        # A free adapter trained on refusals would learn style-based refusal (the v26a failure); the gate ties it to memory.
        self.ref_adapters = nn.ModuleDict()
        _rr = int(os.environ.get("REF_ADAPTER", "0"))
        if _rr > 0:
            for li in [int(x) for x in os.environ.get("REF_ADAPTER_LAYERS", "19,20,21,22,23").split(",")]:
                A = nn.Linear(d_model, _rr, bias=False, dtype=torch.float32)
                B = nn.Linear(_rr, d_model, bias=False, dtype=torch.float32)
                nn.init.normal_(A.weight, std=d_model ** -0.5); nn.init.zeros_(B.weight)
                self.ref_adapters[str(li)] = nn.Sequential(A, B)
            self.model.add_module("ref_adapters", self.ref_adapters)
        self.bypass_memory: bool = False
        self._register_hook()
        self.model.to(device=self.cfg.device)
        if memory_type in ("titans", "nested"):
            # Keep online fast-weight / nested layers in float32 for precision
            self.memory.to(device=self.cfg.device, dtype=torch.float32)
            for m in getattr(self, "extra_memories", {}).values():
                m.to(device=self.cfg.device, dtype=torch.float32)
        else:
            self.memory.to(device=self.cfg.device, dtype=self.cfg.dtype)

    def _register_hook(self) -> None:
        def hook(_module: nn.Module, _inp: tuple, out):
            if self.bypass_memory:
                return out
            if isinstance(out, tuple):
                return (self.memory(out[0]),) + tuple(out[1:])
            return self.memory(out)

        layers = self.model.model.layers
        layers[self.hook_layer_idx].register_forward_hook(hook)

        def make_hook(mod: nn.Module, li: int = -1):
            silence = li == 22 and os.environ.get("L22_SILENCE", "0") == "1"   # v22 (Carbon a5 B2): L22 output scaled by L18 p_found
            def run(h0):
                o = mod(h0)
                if silence:
                    pf = self.memory.__dict__.get("_pf_now")
                    if pf is not None and pf.shape[:2] == h0.shape[:2]:
                        o = h0 + pf.to(o.dtype) * (o - h0)
                return o
            def h(_m, _i, out):
                if self.bypass_memory:
                    return out
                if isinstance(out, tuple):
                    return (run(out[0]),) + tuple(out[1:])
                return run(out)
            return h

        for li, mod in getattr(self, "extra_memories", {}).items():
            layers[li].register_forward_hook(make_hook(mod, li))

        def make_ref(ad: nn.Module):   # v30b: gated refusal adapter (runs after the memory hook on the same layer)
            def run(h0):
                pf = self.memory.__dict__.get("_pf_now")
                if pf is None or pf.shape[:2] != h0.shape[:2]:
                    return h0
                return h0 + ((1.0 - pf.float()) * ad(h0.float())).to(h0.dtype)
            def h(_m, _i, out):
                if self.bypass_memory:
                    return out
                if isinstance(out, tuple):
                    return (run(out[0]),) + tuple(out[1:])
                return run(out)
            return h

        for li_s, ad in getattr(self, "ref_adapters", {}).items():
            layers[int(li_s)].register_forward_hook(make_ref(ad))

        if getattr(self.memory, "sem", ""):   # v19: capture the deep state, then flush the deferred L18 write
            sem_li = int(os.environ.get("SEM_LAYER", 21))
            def cap(_m, _i, out):
                self.memory.__dict__["_sem_Z"] = out[0] if isinstance(out, tuple) else out
            layers[sem_li].register_forward_hook(cap)
            def flush(_m, _i, out):
                Z = self.memory.__dict__.pop("_sem_Z", None)
                if Z is not None and self.memory.__dict__.get("_pending") is not None:
                    self.memory.flush_sem(Z)
                return out
            self.model.register_forward_hook(flush)

    def save_memory(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.memory.state_dict(), p)

    def load_memory(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.cfg.device)
        self.memory.load_state_dict(state)

    def save_unified_model(self, path: str | Path) -> None:
        """Save the entire unified model (Base LLM + internal memory & buffers) atomically as one file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".pt.tmp")
        torch.save(self.model.state_dict(), tmp)
        tmp.replace(p)

    def load_unified_model(self, path: str | Path) -> None:
        """Load the entire unified model (including internal memory buffers M/S)."""
        state = torch.load(path, map_location=self.cfg.device)
        self.model.load_state_dict(state)

    @torch.no_grad()
    def memorize_text(self, text: str) -> None:
        """Online test-time memorization: updates internal memory buffers without backprop."""
        if not isinstance(self.memory, (NeuralMemoryLayer, NestedMemoryLayer)):
            return
        self.model.eval()
        self.memory.online_update = True
        self.bypass_memory = False
        self.memory.keep_grad_state = False
        try:  # same chat template as training / chat, so the write gate sees the format it was trained on
            text = self.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
        except Exception:
            pass
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.cfg.device)
        _ = self.model(input_ids=inputs["input_ids"])

    @torch.no_grad()
    def end_session(self) -> dict:
        """End of a chat: consolidate medium-term memory (M) into long-term slots (forward-only)."""
        if isinstance(self.memory, NestedMemoryLayer):
            self.memory.keep_grad_state = False
            return self.memory.consolidate()
        return {}

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 128, update_memory: bool = True) -> str:
        self.model.eval()
        msgs = [{"role": "user", "content": prompt}]
        from sys_prompt import with_sys   # a18 D1 (GEN_SYS=1), same prompt as training encode_qa
        msgs = with_sys(msgs, prompt)
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                text = self.tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = self.tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            text = f"User: {prompt}\nAssistant: "
        think = bool(getattr(self.cfg, "think_recall", False)) and "<think>" in text
        if think:   # open the think block: model writes a recall note (or closes it at once for general chat)
            text = text[: text.rindex("<think>") + len("<think>")]
            max_new_tokens += 48
            prefix = getattr(self, "think_prefix", "") or ""
            if prefix:   # test-time cue: start the recall note for the model (e.g. "สิ่งที่ผู้ใช้เคยบอกไว้:")
                text += "\n" + prefix
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.cfg.device)

        eos_ids = [self.tokenizer.eos_token_id]
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id not in eos_ids:
            eos_ids.append(im_end_id)

        if isinstance(self.memory, (NeuralMemoryLayer, NestedMemoryLayer)):
            self.memory.online_update = bool(update_memory)
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eos_ids
            )
            self.memory.online_update = True
        else:
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eos_ids
            )

        decoded = self.tokenizer.decode(
            out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        self.last_think = ""
        if think:
            if "</think>" in decoded:
                self.last_think, decoded = decoded.split("</think>", 1)
                self.last_think, decoded = self.last_think.strip(), decoded.strip()
            else:   # never closed: no final answer
                self.last_think, decoded = decoded, ""
            if getattr(self, "think_prefix", ""):
                self.last_think = (self.think_prefix + " " + self.last_think).strip()
        for stop_str in ("\nuser", "\nassistant", "user\n", "assistant\n"):
            if stop_str in decoded:
                decoded = decoded.split(stop_str, 1)[0].strip()
        return decoded
