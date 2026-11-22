"""Minimal cumulative LoRA (adapter_mode=cumulative).

The main path keeps one cumulative adapter: later rounds continue training on
the same base + promoted adapter — never a fresh randomly-initialized adapter
per round.  Merge is allowed only with an export/reload logprob equivalence
check and a full-weight identity update.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn

from rsi.contracts.errors import ProtocolViolation


@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    target_suffixes: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        # hybrid linear-attention blocks (Qwen3.x): the attention-equivalent
        # projections live under linear_attn.*
        "out_proj",
        "in_proj_qkv",
    )

    @property
    def scale(self) -> float:
        return self.alpha / max(1, self.rank)


def freeze_non_lora_(model: Any) -> int:
    """Freeze every parameter except LoRA A/B.  Returns trainable count.

    Cumulative-adapter main path (task book §9.5): training updates the LoRA
    adapter only; base weights stay frozen until an explicit merge.
    """
    trainable = 0
    lora_ids = set()
    for module in model.modules():
        if isinstance(module, LoRALinear):
            lora_ids.add(id(module.lora_A))
            lora_ids.add(id(module.lora_B))
    for p in model.parameters():
        if id(p) in lora_ids:
            p.requires_grad = True
            trainable += 1
        else:
            p.requires_grad = False
    return trainable


def lora_param_count(model: Any) -> int:
    n = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            n += module.lora_A.numel() + module.lora_B.numel()
    return n


class LoRALinear(nn.Module):
    """Wraps a torch.nn.Linear with a low-rank residual (registered module).

    A/B live in float32 on the base module's device (optimizer-friendly);
    ``forward`` casts for the low-rank matmul so bf16/fp16 bases work — the
    original fp32-only matmul broke every GPU bf16 run at the first generate.
    """

    def __init__(self, base: nn.Linear, cfg: LoRAConfig):
        super().__init__()
        self.base = base
        self.cfg = cfg
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.zeros(base.in_features, cfg.rank, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(cfg.rank, base.out_features, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: Any) -> Any:
        out = self.base(x)
        a = self.lora_A.to(dtype=x.dtype, device=x.device)
        b = self.lora_B.to(dtype=x.dtype, device=x.device)
        lora = (x @ a @ b) * self.cfg.scale
        return out + lora.to(out.dtype)


def apply_lora(model: Any, cfg: LoRAConfig) -> dict[str, LoRALinear]:
    """Replace matching Linear modules with LoRALinear; returns the wrappers."""
    replaced: dict[str, LoRALinear] = {}
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and any(name.endswith(s) for s in cfg.target_suffixes):
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            wrapper = LoRALinear(module, cfg)
            setattr(parent, child, wrapper)
            replaced[name] = wrapper
    return replaced


def lora_state_dict(model: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            out[f"{name}.lora_A"] = module.lora_A.detach().cpu().clone()
            out[f"{name}.lora_B"] = module.lora_B.detach().cpu().clone()
    return out


def load_lora_state_dict(model: Any, state: Mapping[str, Any], *, strict: bool = False) -> None:
    """Load LoRA A/B tensors into wrapped modules.

    ``strict=True`` (guide §7.5: formal training/eval loads) requires EVERY
    wrapped module to have both keys AND every state key to match a wrapped
    module with the exact shape/rank — partial-key loading silently produced
    "trained" models with freshly-random A matrices in the missing layers.
    ``strict=False`` keeps the legacy subset behavior for toy diagnostics.
    """
    import torch

    wrapped: dict[str, LoRALinear] = {
        name: module for name, module in model.named_modules() if isinstance(module, LoRALinear)
    }
    if strict:
        missing = [
            f"{name}.lora_A/lora_B"
            for name in wrapped
            if f"{name}.lora_A" not in state or f"{name}.lora_B" not in state
        ]
        if missing:
            raise ProtocolViolation(
                f"strict adapter load: {len(missing)}/{len(wrapped)} wrapped modules have no "
                f"state keys (first: {missing[0]}) — refusing partial load"
            )
        unknown = [k for k in state if not any(k == f"{n}.lora_A" or k == f"{n}.lora_B" for n in wrapped)]
        if unknown:
            raise ProtocolViolation(
                f"strict adapter load: {len(unknown)} state keys match no wrapped module "
                f"(first: {unknown[0]}) — geometry mismatch"
            )
    for name, module in wrapped.items():
        key_a, key_b = f"{name}.lora_A", f"{name}.lora_B"
        if key_a in state:
            if state[key_a].shape != module.lora_A.shape:
                raise ProtocolViolation(
                    f"adapter shape mismatch {key_a}: state {tuple(state[key_a].shape)} "
                    f"vs module {tuple(module.lora_A.shape)}"
                )
            with torch.no_grad():
                module.lora_A.copy_(state[key_a])
        if key_b in state:
            if state[key_b].shape != module.lora_B.shape:
                raise ProtocolViolation(
                    f"adapter shape mismatch {key_b}: state {tuple(state[key_b].shape)} "
                    f"vs module {tuple(module.lora_B.shape)}"
                )
            with torch.no_grad():
                module.lora_B.copy_(state[key_b])


def adapter_digest(state: Mapping[str, Any]) -> str:
    """Content digest over FULL tensor payloads (dtype/shape/bytes per key).

    The old first-64-element head made two adapters that agree on a prefix and
    diverge later claim the same identity; the key count made every adapter
    with equal geometry identical (guide §7.4 / §2 providers/factory P0).
    """
    import hashlib

    h = hashlib.sha256()
    for key in sorted(state.keys()):
        v = state[key]
        try:
            raw = v.detach().cpu().numpy().tobytes()
        except Exception:  # noqa: BLE001 - non-tensor payload falls back to repr
            raw = repr(v).encode()
        h.update(key.encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(str(v.dtype).encode())
        h.update(raw)
    return h.hexdigest()


def merge_lora_(model: Any) -> None:
    """Fold LoRA weights into the base Linear modules (destructive).

    Callers must run an export/reload logprob equivalence check afterwards.
    """
    import torch

    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            with torch.no_grad():
                delta = (module.lora_A @ module.lora_B) * module.cfg.scale
                module.base.weight += delta.t().to(module.base.weight.dtype)
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, module.base)
