"""Unit tests for rsi.training.lora.load_init_adapter (plan §5.3 init path).

B2 smoke pwgza postmortem (2026-12-07): the function had NEVER been
exercised end-to-end (B1 = raw base; no test imported it) and died on all
16 ranks with NameError: 'Path' not defined.  These tests pin the full
strict-load contract so the STAGE 2 pytest gate can never again pass with
this path broken.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rsi.contracts.errors import ProtocolViolation
from rsi.training.lora import LoRAConfig, LoRALinear, adapter_digest, load_init_adapter


def _block() -> nn.Module:
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = LoRALinear(nn.Linear(8, 8), LoRAConfig(rank=4, alpha=8.0))

    return Block()


def _state(model: nn.Module) -> dict[str, torch.Tensor]:
    names = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    assert len(names) == 1
    w = names[0]
    return {f"{w}.lora_A": torch.randn(8, 4), f"{w}.lora_B": torch.randn(4, 8)}


def test_missing_ref_raises_protocol_violation(tmp_path: Path) -> None:
    model = _block()
    with pytest.raises(ProtocolViolation):
        load_init_adapter(model, tmp_path / "does_not_exist", strict=True)


def test_dir_ref_loads_adapter_pt_bit_exact(tmp_path: Path) -> None:
    src, dst = _block(), _block()
    state = _state(src)
    (tmp_path / "adapter.pt").write_bytes(b"")  # replaced below with tensors
    torch.save(state, tmp_path / "adapter.pt")
    with torch.no_grad():  # perturb the destination away from src
        for p in dst.parameters():
            if p.requires_grad:
                p.add_(1.0)
    info = load_init_adapter(dst, tmp_path, strict=True)
    assert info["keys"] == len(state)
    loaded = {k: v for k, v in dst.lin.state_dict().items() if "lora_" in k}
    for k, v in state.items():
        short = k.split(".", 1)[1]
        assert torch.equal(loaded[short], v), k
    assert info["digest"] == adapter_digest(state)


def test_digest_matches_adapter_digest(tmp_path: Path) -> None:
    src, dst = _block(), _block()
    state = _state(src)
    torch.save(state, tmp_path / "adapter.pt")
    info = load_init_adapter(dst, tmp_path, strict=True)
    assert info["digest"] == adapter_digest(state)


def test_strict_refuses_unknown_key(tmp_path: Path) -> None:
    dst = _block()
    state = _state(dst)
    state["ghost.lora_A"] = torch.zeros(4, 8)
    torch.save(state, tmp_path / "adapter.pt")
    with pytest.raises(ProtocolViolation):
        load_init_adapter(dst, tmp_path, strict=True)


def test_strict_refuses_shape_mismatch(tmp_path: Path) -> None:
    dst = _block()
    state = _state(dst)
    bad = {k: (torch.zeros(2, 8) if k.endswith("lora_A") else v) for k, v in state.items()}
    torch.save(bad, tmp_path / "adapter.pt")
    with pytest.raises(ProtocolViolation):
        load_init_adapter(dst, tmp_path, strict=True)


def test_strict_refuses_missing_module_keys(tmp_path: Path) -> None:
    dst = _block()
    state = _state(dst)
    torch.save({f"{k}.lora_A": v for k, v in state.items()}, tmp_path / "adapter.pt")
    with pytest.raises(ProtocolViolation):
        load_init_adapter(dst, tmp_path, strict=True)
