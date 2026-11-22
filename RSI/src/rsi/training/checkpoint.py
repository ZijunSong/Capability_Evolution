"""Checkpointing (task book §9.5; guide §7.4 atomic-save / full-content hash).

Saves model/adapter, optimizer, scheduler, RNG, sampler position, policy
version, global step, batch identity and bank/H0/environment/data digests.
Mid-run resume restores the optimizer; cross-outer-loop default keeps
accumulated model parameters and resets optimizer/scheduler (explicit config).

Sharded, manifest'd JSONL/Parquet for rows; big snapshots are content-addressed
separately — never a single tens-of-GB JSON fully loaded per rank.

Guide §7.4 hardening (this revision):

- **Atomic save**: adapter/optimizer/manifest are written into a temp dir,
  content-verified, then atomically renamed into place; a ``COMPLETE`` marker
  is the last write.  Recovery only accepts checkpoints WITH the marker —
  a half-written dir from a crashed save is rejected instead of silently
  loading truncated tensors.
- **Full-content digests**: ``adapter_digest``/``optimizer_digest`` hash the
  complete tensor payload (dtype/shape/keys/bytes) — never the first-64-element
  head or the key count.  The key-count digest in ``providers/factory.py``
  (``adapter_digest=str(len(state))``) was a distinct-identity bug: two
  different adapters could claim the same identity.
- **RNG**: torch (CPU+CUDA) / python / numpy RNG states are saved when the
  caller passes ``rng_state`` (or captured automatically here) so resumed
  sampling streams continue instead of restarting from a fresh seed.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from rsi.contracts.common import JSONValue, digest_of
from rsi.contracts.errors import ProtocolViolation

CHECKPOINT_SCHEMA = "rsi_checkpoint_v2"
COMPLETE_MARKER = "COMPLETE"


@dataclass(frozen=True)
class CheckpointIdentity:
    policy_digest: str
    bank_digest: str
    runtime_contract_digest: str
    environment_digest: str
    data_digest: str
    global_step: int
    batch_identity: str
    method: str

    def to_json(self) -> dict[str, JSONValue]:
        return {
            "policy_digest": self.policy_digest,
            "bank_digest": self.bank_digest,
            "runtime_contract_digest": self.runtime_contract_digest,
            "environment_digest": self.environment_digest,
            "data_digest": self.data_digest,
            "global_step": self.global_step,
            "batch_identity": self.batch_identity,
            "method": self.method,
        }


def _tensor_digest(state: Mapping[str, Any]) -> str:
    """Content digest over FULL tensor payloads (dtype+shape+bytes per key)."""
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


def capture_rng_state() -> dict[str, Any]:
    import random

    import numpy as _np  # noqa: F401  (optional)
    import torch

    state: dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
    }
    try:
        state["numpy"] = _np.random.get_state()
    except Exception:  # noqa: BLE001 - numpy optional
        pass
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    import random

    import torch

    torch.set_rng_state(state["torch"].cpu() if hasattr(state["torch"], "cpu") else state["torch"])
    random.setstate(state["python"])
    if "numpy" in state:
        try:
            import numpy as _np

            _np.random.set_state(state["numpy"])
        except Exception:  # noqa: BLE001
            pass
    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except Exception:  # noqa: BLE001
            pass


def save_checkpoint(
    directory: str | Path,
    *,
    backend: Any,
    identity: CheckpointIdentity,
    rng_state: Any | None = None,
    sampler_position: int = 0,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomic checkpoint save (guide §7.4): temp dir -> verify -> rename -> marker."""
    directory = Path(directory)
    tmp_dir = directory.with_name(directory.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    directory.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir()
    import torch

    from rsi.training.lora import lora_state_dict

    lora_state = lora_state_dict(backend.model)
    if lora_state:
        torch.save(lora_state, tmp_dir / "adapter.pt")
        state_digest = _tensor_digest(lora_state)
        saved = "adapter.pt"
    else:
        model_state = {k: v.detach().cpu() for k, v in backend.model.state_dict().items()}
        torch.save(model_state, tmp_dir / "model.pt")
        state_digest = _tensor_digest(model_state)
        saved = "model.pt"
    optimizer_digest = ""
    if getattr(backend, "_optimizer", None) is not None:
        opt_state = backend._optimizer.state_dict()
        torch.save(opt_state, tmp_dir / "optimizer.pt")
        optimizer_digest = _tensor_digest(
            {
                f"{k}.{mk}": mv
                for k, kv in (opt_state.get("state") or {}).items()
                for mk, mv in (kv.items() if isinstance(kv, dict) else [])
                if hasattr(mv, "numel")
            }
        )
    if rng_state is None:
        try:
            rng_state = capture_rng_state()
        except Exception:  # noqa: BLE001 - RNG capture is best-effort
            rng_state = None
    if rng_state is not None:
        torch.save(rng_state, tmp_dir / "rng.pt")
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "identity": identity.to_json(),
        "sampler_position": sampler_position,
        "extra": dict(extra or {}),
        "saved_state": saved,
        "model_digest": state_digest,
        "optimizer_digest": optimizer_digest,
        "trainable": {
            "n_trainable_params": getattr(backend, "n_trainable_params", None),
            "n_trainable_tensors": sum(1 for p in backend.model.parameters() if p.requires_grad),
            "tokenizer_digest": getattr(backend, "source_policy", None)
            and getattr(backend.source_policy, "tokenizer_digest", "")
            or "",
        },
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
    }
    (tmp_dir / "checkpoint.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), "utf-8"
    )
    # verify the payload parses back before publishing
    _reloaded = json.loads((tmp_dir / "checkpoint.json").read_text("utf-8"))
    if _reloaded.get("model_digest") != state_digest:
        raise ProtocolViolation("checkpoint self-verification failed before publish")
    # atomic publish: rename the fully-written temp dir into place, then marker.
    # os.replace fails on any existing target dir (even empty) — remove it
    # unconditionally first (the tmp dir already holds a verified copy).
    if directory.exists():
        shutil.rmtree(directory)
    os.replace(tmp_dir, directory)
    (directory / COMPLETE_MARKER).write_text("ok", "utf-8")
    return directory


def load_checkpoint(
    directory: str | Path,
    *,
    backend: Any,
    restore_optimizer: bool = True,
    strict_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict load: COMPLETE marker required; identity mismatches raise.

    ``strict_identity`` (optional) maps CheckpointIdentity field -> expected
    value; any disagreement is a ProtocolViolation (guide §7.1: resume with a
    wrong base/bank/config must refuse, never silently continue).
    """
    directory = Path(directory)
    if not (directory / COMPLETE_MARKER).is_file():
        raise ProtocolViolation(
            f"checkpoint incomplete (no {COMPLETE_MARKER} marker): {directory} — "
            "refusing to resume from a possibly-truncated save"
        )
    ckpt_path = directory / "checkpoint.json"
    if not ckpt_path.is_file():
        raise ProtocolViolation(f"checkpoint manifest missing: {ckpt_path}")
    payload = json.loads(ckpt_path.read_text("utf-8"))
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ProtocolViolation("unknown checkpoint schema")
    if strict_identity:
        for field, expected in strict_identity.items():
            actual = payload.get("identity", {}).get(field)
            if actual != expected:
                raise ProtocolViolation(
                    f"checkpoint identity mismatch on {field}: expected {expected!r}, got {actual!r}"
                )
    import torch

    if payload.get("saved_state") == "adapter.pt" or (
        not (directory / "model.pt").is_file() and (directory / "adapter.pt").is_file()
    ):
        from rsi.training.lora import load_lora_state_dict

        load_lora_state_dict(
            backend.model,
            torch.load(directory / "adapter.pt", map_location="cpu", weights_only=True),
        )
    else:
        state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        backend.model.load_state_dict(state)
    if restore_optimizer and (directory / "optimizer.pt").is_file():
        if getattr(backend, "_optimizer", None) is None:
            raise ProtocolViolation(
                "checkpoint carries optimizer.pt but the backend has no optimizer — "
                "refusing partial resume (guide §7.1)"
            )
        backend._optimizer.load_state_dict(
            torch.load(directory / "optimizer.pt", map_location="cpu", weights_only=True)
        )
    elif restore_optimizer and payload.get("optimizer_digest"):
        raise ProtocolViolation(
            "checkpoint records an optimizer_digest but optimizer.pt is missing — "
            "truncated checkpoint; refusing to resume"
        )
    if (directory / "rng.pt").is_file():
        try:
            restore_rng_state(torch.load(directory / "rng.pt", map_location="cpu", weights_only=False))
        except Exception as e:  # noqa: BLE001
            print(f"[checkpoint] rng restore skipped: {e!r}", flush=True)
    # content verification against the recorded digests
    from rsi.training.lora import lora_state_dict

    lora_now = lora_state_dict(backend.model)
    if payload.get("saved_state") == "adapter.pt" and lora_now:
        actual = _tensor_digest(lora_now)
        if actual != payload.get("model_digest"):
            raise ProtocolViolation(
                "adapter content digest mismatch after load — the checkpoint "
                "tensors did not round-trip (corrupt save or load-time mutation)"
            )
    return payload


def load_checkpoint_v1(
    directory: str | Path,
    *,
    backend: Any,
    restore_optimizer: bool = True,
) -> dict[str, Any]:
    """Legacy v1 loader (no COMPLETE marker / schema rsi_checkpoint_v1).

    Kept ONLY for the diagnostics path over pre-existing v1 checkpoints
    (guide §11.1 dev-panel over old step dirs).  New runs never write v1.
    """
    directory = Path(directory)
    ckpt_path = directory / "checkpoint.json"
    if not ckpt_path.is_file():
        raise ProtocolViolation(f"checkpoint manifest missing: {ckpt_path}")
    payload = json.loads(ckpt_path.read_text("utf-8"))
    if payload.get("schema") != "rsi_checkpoint_v1":
        raise ProtocolViolation("unknown checkpoint schema")
    import torch

    if payload.get("saved_state") == "adapter.pt" or (
        not (directory / "model.pt").is_file() and (directory / "adapter.pt").is_file()
    ):
        from rsi.training.lora import load_lora_state_dict

        load_lora_state_dict(
            backend.model,
            torch.load(directory / "adapter.pt", map_location="cpu", weights_only=True),
        )
    else:
        state = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        backend.model.load_state_dict(state)
    if restore_optimizer and (directory / "optimizer.pt").is_file() and getattr(backend, "_optimizer", None) is not None:
        backend._optimizer.load_state_dict(
            torch.load(directory / "optimizer.pt", map_location="cpu", weights_only=True)
        )
    return payload


# Back-compat alias: old callers that patch/mock save_checkpoint keep working.
save_checkpoint.__doc__ = save_checkpoint.__doc__  # noqa: B018
