"""Minimal cumulative LoRA (adapter_mode=cumulative).

The main path keeps one cumulative adapter: later rounds continue training on
the same base + promoted adapter — never a fresh randomly-initialized adapter
per round.  Merge is allowed only with an export/reload logprob equivalence
check and a full-weight identity update.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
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
        # P0 §3.2 (frozen_initial): teacher-side scoring temporarily disables
        # the residual so the SAME module acts as the frozen base policy.
        # Student rollout / gradient paths keep it enabled.
        self.residual_enabled = True

    def forward(self, x: Any) -> Any:
        out = self.base(x)
        if not getattr(self, "residual_enabled", True):
            return out
        a = self.lora_A.to(dtype=x.dtype, device=x.device)
        b = self.lora_B.to(dtype=x.dtype, device=x.device)
        lora = (x @ a @ b) * self.cfg.scale
        return out + lora.to(out.dtype)


def set_lora_residual_enabled(model: Any, enabled: bool) -> list[bool]:
    """Toggle every LoRA residual; returns the PREVIOUS states (module order).

    Paired with :func:`restore_lora_residual_states` in a try/finally —
    teacher scoring must restore the student's residual state even when
    scoring raises, or the following optimizer step trains the wrong policy.
    """
    prev: list[bool] = []
    for module in model.modules():
        if isinstance(module, LoRALinear):
            prev.append(bool(module.residual_enabled))
            module.residual_enabled = bool(enabled)
    return prev


def restore_lora_residual_states(model: Any, states: list[bool]) -> None:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.residual_enabled = bool(states.pop(0)) if states else True


def count_lora_wrappers(model: Any) -> int:
    return sum(1 for m in model.modules() if isinstance(m, LoRALinear))


def lora_init_digest(model: Any) -> str:
    """P1 §4: digest of the freshly-initialized adapter (A/B tensors).

    Arms sharing one training seed must record the SAME value — it proves
    they started from identical LoRA coordinates, not just the same seed."""
    from rsi.contracts.common import digest_of

    tensors: dict[str, list[float]] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            tensors[f"{name}.A"] = module.lora_A.detach().float().flatten().tolist()[:64]
            tensors[f"{name}.B"] = module.lora_B.detach().float().flatten().tolist()[:64]
    return digest_of(tensors)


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


# ---------------------------------------------------------------------------
# §5.3 (round plan 20261202): frozen_round_start teacher scoring.
#
# The round-start adapter is captured ONCE as a read-only CPU snapshot; the
# frozen teacher scores through a scoped selector that swaps the snapshot
# tensors in, disables gradients, and restores the live trainable tensors on
# exit.  In-place overwrite is PERMITTED only inside this restore-guaranteed
# scope — permanently overwriting training tensors to "become the teacher" is
# forbidden (round plan §5.3: 禁止通过原地覆盖训练参数来切换教师).
#
# The original base round (B1) uses an EMPTY snapshot: teacher == the frozen
# base, implemented exactly like the legacy frozen_initial path (residual
# disabled), so B1's teacher identity carries no tensor payload.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundStartSnapshot:
    """Read-only round-start adapter snapshot (CPU float32 clones).

    ``state`` maps ``<module>.lora_A``/``.lora_B`` to detached CPU tensors.
    ``state == {}`` is the VALID empty snapshot (round start == the base
    model; teacher scoring disables the residual instead of swapping).
    """

    state: Mapping[str, Any]
    digest: str
    n_tensors: int

    @property
    def is_empty(self) -> bool:
        return not self.state


def capture_round_start_snapshot(model: Any) -> RoundStartSnapshot:
    """Snapshot every LoRA A/B tensor (CPU fp32 clones, read-only).

    Call AFTER the round-start adapter state is fully assembled (LoRA apply +
    init-adapter load + cross-rank broadcast + consistency verify) and BEFORE
    the optimizer takes any step — the snapshot IS the round identity.
    """
    import torch as _torch

    from rsi.contracts.common import digest_of as _digest_of

    state = lora_state_dict(model)  # already detached CPU clones
    if state:
        frozen = {k: _torch.tensor(v, dtype=_torch.float32) for k, v in state.items()}
    else:
        frozen = {}
    return RoundStartSnapshot(state=frozen, digest=adapter_digest(frozen), n_tensors=len(frozen))


class round_start_teacher_scope:
    """Context manager: score under the FROZEN round-start adapter.

    - empty snapshot  -> residual disabled (identical to the legacy
      ``set_lora_residual_enabled(False)`` frozen-base teacher);
    - non-empty       -> save live A/B (GPU), load the snapshot tensors, run
      the block, then RESTORE the live tensors in ``finally`` even when the
      body raises — a teacher scope that leaks its restore would corrupt the
      next optimizer step (same contract as set_lora_residual_enabled).

    Geometry is validated on entry (strict load semantics): a snapshot whose
    keys/shapes disagree with the wrapped modules is a round-identity failure,
    never a silent partial swap.
    """

    def __init__(self, model: Any, snapshot: RoundStartSnapshot):
        self._model = model
        self._snapshot = snapshot
        self._saved: dict[str, Any] | None = None
        self._prev_residual: list[bool] | None = None
        self._prev_training = False

    def __enter__(self) -> "round_start_teacher_scope":
        import torch as _torch

        model = self._model
        self._prev_training = bool(getattr(model, "training", False))
        model.eval()
        if self._snapshot.is_empty:
            self._prev_residual = set_lora_residual_enabled(model, False)
            return self
        self._saved = lora_state_dict(model)  # live tensors (CPU clones)
        # restore-guaranteed swap: load_snapshot raises BEFORE any partial
        # state is left behind only if we swap per-module after full
        # validation, so validate first, then copy.
        wrapped = {
            name: m for name, m in model.named_modules() if isinstance(m, LoRALinear)
        }
        missing = [
            n for n in wrapped if f"{n}.lora_A" not in self._snapshot.state or f"{n}.lora_B" not in self._snapshot.state
        ]
        if missing:
            raise ProtocolViolation(
                f"round-start snapshot is missing keys for {len(missing)}/{len(wrapped)} "
                f"wrapped modules (first: {missing[0]}) — round identity mismatch"
            )
        unknown = [
            k
            for k in self._snapshot.state
            if not any(k == f"{n}.lora_A" or k == f"{n}.lora_B" for n in wrapped)
        ]
        if unknown:
            raise ProtocolViolation(
                f"round-start snapshot has {len(unknown)} keys matching no wrapped module "
                f"(first: {unknown[0]}) — geometry mismatch"
            )
        for name, module in wrapped.items():
            for suffix in ("lora_A", "lora_B"):
                snap_t = self._snapshot.state[f"{name}.{suffix}"]
                live_t = getattr(module, suffix)
                if tuple(snap_t.shape) != tuple(live_t.shape):
                    raise ProtocolViolation(
                        f"round-start snapshot shape mismatch {name}.{suffix}: "
                        f"{tuple(snap_t.shape)} vs live {tuple(live_t.shape)}"
                    )
                with _torch.no_grad():
                    live_t.copy_(snap_t.to(device=live_t.device, dtype=live_t.dtype))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        import torch as _torch

        if self._snapshot.is_empty:
            if self._prev_residual is not None:
                restore_lora_residual_states(self._model, self._prev_residual)
        elif self._saved is not None:
            # restore the LIVE trainable tensors (bit-exact) before anything else
            for name, module in self._model.named_modules():
                if isinstance(module, LoRALinear):
                    for suffix in ("lora_A", "lora_B"):
                        saved_t = self._saved.get(f"{name}.{suffix}")
                        if saved_t is not None:
                            live_t = getattr(module, suffix)
                            with _torch.no_grad():
                                live_t.copy_(saved_t.to(device=live_t.device, dtype=live_t.dtype))
            self._saved = None
        if self._prev_training:
            self._model.train()
        return False  # never swallow the body's exception


def load_init_adapter(model: Any, adapter_ref: str | Path, *, strict: bool = True) -> dict[str, Any]:
    """Load the round-start (parent) adapter into freshly-wrapped LoRA modules.

    ``adapter_ref`` is an export directory (``adapter.pt`` inside) or a .pt
    file.  Strict load (guide §7.5): every wrapped module must receive both
    keys, no unknown keys, exact shapes — a partial parent load would silently
    start the round from random A matrices in the missing layers.
    """
    import torch

    path = Path(adapter_ref)
    if path.is_dir():
        path = path / "adapter.pt"
    if not path.is_file():
        raise ProtocolViolation(f"init_adapter points at a missing adapter: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, Mapping):
        raise ProtocolViolation(f"init_adapter payload at {path} is not a state mapping")
    load_lora_state_dict(model, state, strict=strict)
    return {
        "path": str(path),
        "keys": len(state),
        "digest": adapter_digest(state),
    }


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
