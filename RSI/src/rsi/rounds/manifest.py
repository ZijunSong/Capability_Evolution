"""Cross-round pair_manifest.json (plan §2.5 / §7 tail).

Every run locks: base fingerprint, input adapter SHA256, deployment bank
digest, teacher bank digest, actual source-tree digest, split digest,
schedule digest, resolved config digest and the candidate lineage.  New
rounds get their own directory.  This manifest is the SINGLE acceptance and
deployment entry point — the runtime ``round_manifest.json`` written by
``training/service.py`` is the per-process identity lock; this one is the
round artifact the driver and the final report read.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from rsi.contracts.errors import ProtocolViolation

PAIR_MANIFEST_FIELDS = (
    "base_model_id",
    "adapter_path",
    "adapter_sha256",
    "deploy_bank_path",
    "deploy_bank_digest",
    "teacher_bank_digest",
    "runtime_config",
    "split_digest",
    "schedule_digest",
    "source_tree_digest",
    "parent_pair",
    "internalized_capabilities",
    "runtime_retained_capabilities",
    "training_optimizer_steps",
    "cumulative_optimizer_steps",
    "lineage",
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_tree_digest(src_root: str | Path = "src/rsi") -> str:
    """SHA256 over every .py file under the source root (sorted, relative path + bytes)."""
    root = Path(src_root)
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    for p in files:
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def write_pair_manifest(out_path: str | Path, **fields: Any) -> dict[str, Any]:
    """Write the pair manifest; missing required fields are a hard error."""
    missing = [k for k in PAIR_MANIFEST_FIELDS if k not in fields]
    if missing:
        raise ProtocolViolation(
            f"pair manifest missing required identity fields: {missing} (plan §2.5)"
        )
    payload = dict(fields)
    payload["schema"] = "round_pair_manifest_v1"
    payload["digest"] = hashlib.sha256(
        json.dumps({k: v for k, v in payload.items() if k != "digest"}, sort_keys=True, default=str).encode()
    ).hexdigest()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return payload


def verify_pair_manifest(path: str | Path, **expected: Any) -> dict[str, Any]:
    """Verify a written pair manifest against expected identity fields.

    Only the fields the caller passes are compared; unknown fields in the
    file are fine.  A mismatch is a hard identity failure.
    """
    p = Path(path)
    if not p.is_file():
        raise ProtocolViolation(f"pair manifest missing: {p}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    mismatches = []
    for k, want in expected.items():
        got = payload.get(k)
        if isinstance(got, Mapping) and isinstance(want, Mapping):
            for kk in want:
                if got.get(kk) != want[kk]:
                    mismatches.append(f"{k}.{kk}: got {got.get(kk)!r} want {want[kk]!r}")
        elif got != want:
            mismatches.append(f"{k}: got {got!r} want {want!r}")
    if mismatches:
        raise ProtocolViolation(
            f"pair manifest identity mismatch at {p}: " + "; ".join(mismatches)
        )
    return payload
