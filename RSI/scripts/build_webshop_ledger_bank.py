#!/usr/bin/env python3
"""Build the WebShop ledger bank: round_b0_w1_only + candidate_ledger
(single variable = the new view-layer component; the 5 inherited components
stay byte-identical to the R arm).  Doc webshop_viewlayer_ledger_probe_20261206.md.

The ledger component file inside round_b0_ledger/components/ is the SOURCE OF
TRUTH — this script never deletes it; it only verifies the 5 inherited files
against the w1_only base and repairs the manifest.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
SRC = RSI_ROOT / "banks/webshop_round_20261203/round_b0_w1_only"
DST = RSI_ROOT / "banks/webshop_round_20261203/round_b0_ledger"

LEDGER_ENTRY = {
    "alignment_hints": {},
    "conflicts_with": [],
    "depends_on": [],
    "entrypoint": "components.candidate_ledger:CandidateLedger",
    "files": ["components/candidate_ledger.py"],
    "hook_order": 100,
    "id": "candidate_ledger",
    "kind": "other",
    "provenance": {"built_by": "build_webshop_ledger_bank.py",
                   "doc": "docs/webshop_viewlayer_ledger_probe_20261206.md"},
    "required_capabilities": [],
    "resource_caps": {},
    "state_schema": {},
    "version": "1",
}


def main() -> int:
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "components").mkdir(parents=True, exist_ok=True)

    # inherited components: copy missing ones, then byte-identity audit
    for f in sorted((SRC / "components").glob("*.py")):
        dst_f = DST / "components" / f.name
        if not dst_f.exists():
            shutil.copy2(f, dst_f)
            print(f"  copied missing {f.name}")
        a = f.read_bytes()
        b = dst_f.read_bytes()
        assert a == b, f"component drifted vs w1_only: {f.name}"
    print("  5 inherited components byte-identical OK")

    ledger_f = DST / "components" / "candidate_ledger.py"
    assert ledger_f.is_file(), "candidate_ledger.py missing (source of truth)"
    sys.path.insert(0, str(RSI_ROOT / "src"))
    sys.path.insert(0, str(DST))
    from components.candidate_ledger import CandidateLedger  # noqa: F401
    print("  candidate_ledger imports OK")

    manifest_path = DST / "manifest.json"
    if not manifest_path.exists():
        shutil.copy2(SRC / "manifest.json", manifest_path)
    manifest = json.loads(manifest_path.read_text())
    ids = [c["id"] for c in manifest["components"]]
    if "candidate_ledger" not in ids:
        manifest["components"].append(LEDGER_ENTRY)
    manifest["bank_id"] = "webshop_round_b0_ledger"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    # fresh-process load (digest over final files)
    import subprocess
    chk = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, '/mnt/songzijun/Capability_Evolution/RSI/src');"
         "from rsi.harness.loader import load_bank_ref;"
         f"ref = load_bank_ref('{DST}'); print(ref.bank_digest[:16], len(ref.components))"],
        capture_output=True, text=True, timeout=120)
    assert chk.returncode == 0, chk.stderr[-500:]
    digest, n = chk.stdout.split()
    assert int(n) == 6, f"expected 6 components, got {n}"
    print(f"  ledger bank OK: {digest}  components={n}")
    print(f"  bank_id: {manifest['bank_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
