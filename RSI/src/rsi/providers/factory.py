"""Policy construction from campaign config."""

from __future__ import annotations

import hashlib

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rsi.config import CampaignConfig
from rsi.contracts.errors import ProtocolViolation


def resolve_adapter_ref(ref: str, root: Any = None) -> Path:
    """Resolve an adapter reference (export dir or ``adapter.pt``) to a path.

    Round plan §6.1/§6.5: round entries and the evolution entrypoint receive a
    parent/child adapter REF (config string, CLI arg or manifest field).
    Relative refs resolve against ``root`` when given; a directory ref points
    at its ``adapter.pt``.  Fail-fast on a missing target — a silently
    unresolvable parent ref must never degrade into "train from scratch".
    """
    path = Path(ref)
    if not path.is_absolute() and root is not None:
        path = Path(root) / path
    if path.is_dir():
        path = path / "adapter.pt"
    if not path.is_file():
        raise ProtocolViolation(f"adapter ref points at a missing adapter: {path}")
    return path


# Round plan §5.3: the 27B ALFWorld LoRA geometry (matching the training
# configs' target set) — used whenever an adapter is injected WITHOUT an
# explicit geometry override.
DEFAULT_ADAPTER_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "out_proj",
    "in_proj_qkv",
)


def load_policy_adapter(
    policy: Any,
    adapter_ref: str,
    *,
    rank: int = 32,
    alpha: float = 64.0,
    targets: tuple[str, ...] | None = None,
    root: Any = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Load a trained LoRA adapter into a policy in NATIVE adapter form.

    Round plan §5.3/§6.5: rounds and the evolution entrypoint receive the
    parent/accepted model as an adapter ref and inject it on the SAME base —
    never a merged-model path.  Strict load (guide §7.5) by default; the
    policy artifact identity is refreshed so provenance records the adapter
    content digest (mirrors ``_maybe_load_trained_adapter`` without its env
    gating — callers pass the ref explicitly).

    LoRA A/B parameters are created on the base module's device by
    :func:`rsi.training.lora.apply_lora`, so no device move is needed here.
    """
    import torch

    from rsi.training.lora import LoRAConfig, adapter_digest, apply_lora, load_lora_state_dict

    path = resolve_adapter_ref(str(adapter_ref), root=root)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, Mapping) or not state:
        raise ProtocolViolation(f"adapter payload at {path} is empty or not a state mapping")
    lora_cfg = LoRAConfig(rank=rank, alpha=alpha, target_suffixes=targets or DEFAULT_ADAPTER_TARGETS)
    replaced = apply_lora(policy.model, lora_cfg)
    load_lora_state_dict(policy.model, state, strict=strict)
    matched = sum(1 for k in state if k.endswith(".lora_A"))
    if matched == 0:
        raise ProtocolViolation(
            f"no adapter keys matched the wrapped modules ({len(replaced)} wrapped, "
            f"{len(state)} exported keys) — LoRA geometry mismatch; check the "
            "adapter export and the rank/alpha/targets arguments"
        )
    _digest = adapter_digest(state)
    try:
        pa = policy.policy_artifact
        policy.policy_artifact = type(pa)(
            policy_id=hashlib.sha256((str(pa.policy_id) + "|" + _digest).encode()).hexdigest(),
            base_model_id=f"{pa.base_model_id}+adapter",
            kind="trained",
            adapter_path=str(path),
            adapter_digest=_digest,
            parent_policy_id=str(pa.policy_id),
        )
    except Exception as _e:  # noqa: BLE001 - identity refresh must not block the load
        print(f"[policy-adapter] artifact refresh skipped: {_e!r}", flush=True)
    print(
        f"[policy-adapter] loaded adapter {path} (rank={rank}, alpha={alpha}, "
        f"wrapped={len(replaced)}, keys={len(state)}, digest={_digest[:12]}, strict={strict})",
        flush=True,
    )
    return {"path": str(path), "keys": len(state), "digest": _digest, "wrapped": len(replaced)}


def policy_identity_digest(cfg: CampaignConfig) -> str:
    """PolicyArtifact.policy_id for the configured policy WITHOUT loading weights.

    Mirrors what :class:`rsi.providers.tiny_hf.HFPolicy` records
    (``PolicyArtifact.make(base_model_id, kind="base")``) so multi-worker eval
    can fill its provenance fields without a second 54GB model materialization
    in the parent process (kygt9 OOM chain).
    """
    from rsi.contracts.policy import PolicyArtifact

    policy_cfg = cfg.section("policy")
    provider = str(policy_cfg.get("provider", "scripted"))
    if provider == "tiny_hf":
        base_model_id = "tiny-hf"
    elif provider == "hf_path":
        model_path = policy_cfg.get("model_path")
        if not model_path or str(model_path).startswith("/path/to") or "INJECT" in str(model_path):
            raise ProtocolViolation("policy.model_path must be a real model path for provider=hf_path")
        base_model_id = str(cfg.resolve_path(str(model_path)))
    else:
        raise ProtocolViolation(f"policy_identity_digest: unsupported provider {provider!r}")
    return PolicyArtifact.make(base_model_id, kind="base").policy_id


def build_policy(
    cfg: CampaignConfig,
    *,
    provider_override: str | None = None,
    device: str | None = None,
) -> Any:
    """Build the configured policy.

    ``device`` defaults to cuda when torch sees a GPU (single-node 8-GPU panel
    workers pass ``cuda:0`` under their pinned ``CUDA_VISIBLE_DEVICES``).  On
    cuda the weights load in bfloat16 (rollout-only inference; training
    backends cast at loss level).
    """
    policy_cfg = cfg.section("policy")
    provider = provider_override or str(policy_cfg.get("provider", "scripted"))
    if provider == "scripted":
        from rsi.providers.scripted import ScriptedPolicy

        return ScriptedPolicy()
    if provider == "noop":
        # E0 phase A (audit §4.6/§15): reset then immediately finish — the
        # no-op control that measures the initial-state partial credit.
        from rsi.contracts.action import Finish
        from rsi.providers.scripted import FixedActionPolicy

        return FixedActionPolicy([], base_model_id="e0_noop")
    if provider in ("tiny_hf", "hf_path"):
        from rsi.providers.tiny_hf import HFPolicy, tune_torch_threads

        tune_torch_threads()
        if device is None:
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:  # noqa: BLE001
                device = "cpu"
        elif str(device).startswith("cuda"):
            # 显式 cuda 设备（如 RSI_PROPOSER_DEVICE=cuda:7）必须真能用；否则在
            # model.to(device) 里才 RuntimeError，错误信号被 _lazy_init 吞掉难定位。
            try:
                import torch

                if not torch.cuda.is_available():
                    raise ProtocolViolation(
                        f"policy device {device!r} requested but torch.cuda.is_available() is False "
                        f"(torch {torch.__version__}) — node driver vs torch build mismatch; "
                        "fix the torch pin instead of falling back to CPU"
                    )
                idx = int(str(device).split(":", 1)[1]) if ":" in str(device) else 0
                if idx >= torch.cuda.device_count():
                    raise ProtocolViolation(
                        f"policy device {device!r} out of range: only "
                        f"{torch.cuda.device_count()} CUDA device(s) visible"
                    )
            except ImportError as e:  # noqa: BLE001
                raise ProtocolViolation(f"policy device {device!r} needs torch: {e}") from e
        dtype = "bfloat16" if str(device).startswith("cuda") else "float32"
        policy = None
        if provider == "tiny_hf":
            policy = HFPolicy(device=device, dtype=dtype)
        else:
            model_path = policy_cfg.get("model_path")
            if not model_path or str(model_path).startswith("/path/to") or "INJECT" in str(model_path):
                raise ProtocolViolation(
                    "policy.model_path must be a real model path for provider=hf_path"
                )
            resolved = cfg.resolve_path(str(model_path))
            policy = HFPolicy(model_path=str(resolved), device=device, dtype=dtype)
        return _maybe_load_trained_adapter(policy, cfg)
    if provider == "api":
        raise ProtocolViolation(
            "provider=api is for proposer/assisted mode generation; task rollouts "
            "use a trainable open-weight policy (hf_path) in the main configuration"
        )
    raise ProtocolViolation(f"unknown policy provider {provider!r}")


def _maybe_load_trained_adapter(policy: Any, cfg: Any) -> Any:
    """Load a trained LoRA adapter into the eval policy (env-gated, opt-in).

    Set ``RSI_POLICY_ADAPTER`` to the export directory (or ``adapter.pt``
    file) produced by ``rsi train``'s export step. Optional
    ``RSI_POLICY_ADAPTER_RANK``/``RSI_POLICY_ADAPTER_ALPHA``/
    ``RSI_POLICY_ADAPTER_TARGETS`` (comma-separated) override the LoRA
    geometry; defaults match the pilot training config (r=32, alpha=64,
    the Qwen3.x target set). This is the trained-STUDENT arm of the final
    three-arm evaluation: policy-level internalization under the unchanged
    H0 harness, so the trained-vs-base delta is attributable to training
    alone. Base-harness and bank-harness arms simply omit the env.
    """
    import os

    adapter_ref = os.environ.get("RSI_POLICY_ADAPTER")
    if not adapter_ref:
        return policy
    import torch
    from pathlib import Path

    from rsi.training.lora import LoRAConfig, apply_lora, load_lora_state_dict

    path = Path(adapter_ref)
    if path.is_dir():
        path = path / "adapter.pt"
    if not path.is_file():
        raise ProtocolViolation(f"RSI_POLICY_ADAPTER points to missing adapter: {path}")
    rank = int(os.environ.get("RSI_POLICY_ADAPTER_RANK") or 32)
    alpha = float(os.environ.get("RSI_POLICY_ADAPTER_ALPHA") or 64.0)
    targets_env = os.environ.get("RSI_POLICY_ADAPTER_TARGETS")
    if targets_env:
        targets = tuple(t.strip() for t in targets_env.split(",") if t.strip())
    else:
        targets = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "out_proj",
            "in_proj_qkv",
        )
    lora_cfg = LoRAConfig(rank=rank, alpha=alpha, target_suffixes=targets)
    replaced = apply_lora(policy.model, lora_cfg)
    state = torch.load(path, map_location="cpu", weights_only=False)
    # Guide §7.5: formal adapter loads are STRICT — every wrapped module must
    # have both keys, no unknown keys, exact shapes.  The old subset load
    # silently produced "trained" models with fresh random A matrices in the
    # missing layers ("有 key 加载"不等于完整正确加载).
    strict_load = os.environ.get("RSI_POLICY_ADAPTER_STRICT", "1") != "0"
    load_lora_state_dict(policy.model, state, strict=strict_load)
    matched = sum(1 for k in state if k.endswith(".lora_A"))
    policy.model.to(next((p.device for p in policy.model.parameters()), "cuda"))
    print(
        f"[policy-adapter] loaded trained adapter {path} "
        f"(rank={rank}, alpha={alpha}, wrapped={len(replaced)}, matched={matched}, "
        f"keys={len(state)}, strict={strict_load})",
        flush=True,
    )
    if matched == 0:
        raise ProtocolViolation(
            f"no adapter keys matched the wrapped modules ({len(replaced)} wrapped, "
            f"{len(state)} exported keys) — LoRA geometry mismatch; "
            "check RSI_POLICY_ADAPTER_* env"
        )
    # refresh the policy artifact identity so eval provenance records the adapter
    try:
        from rsi.training.lora import adapter_digest as _content_digest

        pa = policy.policy_artifact
        policy.policy_artifact = type(pa)(
            policy_id=hashlib.sha256(
                (str(pa.policy_id) + "|" + _content_digest(state)).encode()
            ).hexdigest(),
            base_model_id=f"{pa.base_model_id}+adapter",
            kind="trained",
            adapter_path=str(path),
            # full content digest — the old key-count digest gave DIFFERENT
            # adapters the same identity (guide §2 providers/factory P0)
            adapter_digest=_content_digest(state),
            parent_policy_id=str(pa.policy_id),
        )
    except Exception as _e:  # noqa: BLE001
        print(f"[policy-adapter] artifact refresh skipped: {_e!r}", flush=True)
    return policy
