#!/usr/bin/env python3
"""Compile the finish-owner round bank products (plan §4.2/§6.2).

From the E1 27B runtime champion bank (single CompletionGate) compile THREE
products by MUTUALLY EXCLUSIVE decision scope:

- ``full``     — OWNER_MODE=both: delegates to the champion on both scopes
                 (the ablation reference).
- ``residual`` — OWNER_MODE=residual: the ``finish_clear_pending`` scope is
                 removed (neutral finish pass-through, no hint); this is R_r,
                 the bank the STUDENT rolls out under and the DEPLOYMENT
                 candidate.
- ``overlay``  — OWNER_MODE=overlay: renders the selected capability's
                 pre-decision guidance only, no before_finish duty.  This is
                 the teacher's GUIDED side under harness_plan.

Each product keeps the manifest schema (rsi_bank_manifest_v1), records the
champion parent digest and the compile provenance, and differs from the
champion ONLY in the compiled component source — digest identity is
recomputed from the product's own files.

Usage:
    python3 scripts/build_round_banks.py \
        --champion-bank runs/e1_alfworld_27b_r5/candidates/<id>/bank \
        --out-root banks/round_20261202 \
        --capability-id finish_clear_pending
"""

from __future__ import annotations

import argparse
import json
import py_compile
import shutil
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = RSI_ROOT / "banks" / "templates" / "finish_owner_gate.py.template"

PRODUCTS = ("full", "residual", "overlay")
OWNER_MODE_BY_PRODUCT = {"full": "both", "residual": "residual", "overlay": "overlay"}
PRODUCT_ROLES = {
    "full": "ablation reference (champion delegate on both scopes)",
    "residual": "student rollout bank R_r / deployment candidate",
    "overlay": "teacher guided-side hint bank (harness_plan.teacher_overlay_bank)",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion-bank", required=True, help="champion bank dir (manifest.json + components/)")
    ap.add_argument("--out-root", required=True, help="output root, one subdir per product")
    ap.add_argument("--capability-id", default="finish_clear_pending")
    ap.add_argument("--round-tag", default="", help="e.g. round_b1 — lands in provenance")
    args = ap.parse_args()

    champion = Path(args.champion_bank).resolve()
    manifest_path = champion / "manifest.json"
    if not manifest_path.is_file():
        print(f"FATAL: champion bank has no manifest.json at {manifest_path}", file=sys.stderr)
        return 2
    champ_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    champ_components = champ_manifest.get("components") or []
    if len(champ_components) != 1 or str(champ_components[0].get("id")) != "completion_gate":
        print(
            "FATAL: builder expects the E1 27B single-CompletionGate champion; got "
            f"{[c.get('id') for c in champ_components]} — the scope split is defined "
            "against exactly this gate (plan §4.2)",
            file=sys.stderr,
        )
        return 2
    # champion identity: digest of the manifest content (the loader's own
    # BankManifest.digest covers manifest fields; here we pin the FILE digest
    # so the provenance is reproducible without importing bank code)
    import hashlib

    champ_files_digest = hashlib.sha256()
    for f in sorted(champion.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:
            champ_files_digest.update(str(f.relative_to(champion)).encode())
            champ_files_digest.update(f.read_bytes())
    champion_digest = champ_files_digest.hexdigest()

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    if "{{OWNER_MODE}}" not in template:
        print("FATAL: template lost its {{OWNER_MODE}} placeholder", file=sys.stderr)
        return 2

    out_root = Path(args.out_root).resolve()
    summary = {}
    for product in PRODUCTS:
        owner_mode = OWNER_MODE_BY_PRODUCT[product]
        out_dir = out_root / f"{args.capability_id}_{product}" if not args.round_tag else out_root / f"{args.round_tag}_{product}"
        comp_dir = out_dir / "components"
        comp_dir.mkdir(parents=True, exist_ok=True)
        # clean any stale compiled source so digests are pure
        for stale in comp_dir.glob("*.py"):
            stale.unlink()

        src = template.replace("{{OWNER_MODE}}", owner_mode).replace("{{CAPABILITY_ID}}", args.capability_id)
        src_path = comp_dir / "finish_owner_gate.py"
        src_path.write_text(src, encoding="utf-8")
        py_compile.compile(str(src_path), doraise=True)
        (comp_dir / "__pycache__").mkdir(exist_ok=True)

        # import-smoke in a fresh interpreter: class exists, trigger runs on a
        # stub view, and the OWNER_MODE landed correctly.
        import subprocess

        _probe_script = "\n".join(
            [
                "import importlib.util, sys",
                "sys.path.insert(0, sys.argv[4])  # compiled module imports rsi.harness.component",
                "from types import SimpleNamespace",
                "spec = importlib.util.spec_from_file_location('fog', sys.argv[1])",
                "m = importlib.util.module_from_spec(spec)",
                "spec.loader.exec_module(m)",
                "assert m.CAPABILITY_ID == sys.argv[2], m.CAPABILITY_ID",
                "assert m.FinishOwnerGate.OWNER_MODE == sys.argv[3], m.FinishOwnerGate.OWNER_MODE",
                "class _V: pass",
                "v = _V(); v.history = ()",
                "assert m.capability_applies(v) is True",
                "v2 = _V()",
                "v2.history = (SimpleNamespace(event_kind=SimpleNamespace(value='tool_result'),"
                " observation=SimpleNamespace(content='You put the cup on the desk. Task done. success.')),)",
                "assert m.capability_applies(v2) is False, m.capability_applies(v2)",
                "assert m.finish_owner(v) == 'finish_clear_pending'",
                "assert m.finish_owner(v2) == 'verify_other'",
                # the hook methods reference the MODULE-LEVEL OWNER_MODE — a
                # class attribute alone NameErrors at before_model/before_finish
                "assert getattr(m, 'OWNER_MODE', None) == sys.argv[3], 'module-level OWNER_MODE missing'",
                "class _API: pass",
                "comp = m.FinishOwnerGate()",
                "comp.initialize(SimpleNamespace(config={'max_extra_llm_calls': 0}))",
                "eff = comp.before_finish(SimpleNamespace(answer='finish'), v, _API())",
                "print('SMOKE_OK', eff.block)",
            ]
        )
        probe = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _probe_script,
                str(src_path),
                args.capability_id,
                owner_mode,
                str(RSI_ROOT / "src"),
            ],
            capture_output=True,
            text=True,
        )
        if probe.returncode != 0 or "SMOKE_OK" not in probe.stdout:
            print(f"FATAL: product {product} failed import smoke:\n{probe.stdout}\n{probe.stderr}", file=sys.stderr)
            return 2

        comp_manifest = {
            "id": "finish_owner_gate",
            "version": "1",
            "files": ["components/finish_owner_gate.py"],
            "entrypoint": "components.finish_owner_gate:FinishOwnerGate",
            "depends_on": [],
            "conflicts_with": [],
            "hook_order": 100,
            "required_capabilities": [],
            "state_schema": {},
            "resource_caps": {},
            "provenance": {
                "built_by": "scripts/build_round_banks.py",
                "plan": "HarnessOPD_RSI_Code_and_Experiment_Plan.md §4.2",
                "champion_bank": str(champion),
                "champion_files_digest": champion_digest,
                "owner_mode": owner_mode,
                "product": product,
                "product_role": PRODUCT_ROLES[product],
                "round_tag": args.round_tag,
                "capability_id": args.capability_id,
            },
            "alignment_hints": {},
            "kind": "other",
        }
        product_manifest = {
            "bank_id": f"{args.round_tag or 'round'}_{product}",
            "schema_version": champ_manifest.get("schema_version", "rsi_bank_manifest_v1"),
            "components": [comp_manifest],
            "hooks": [],
            "tools": [],
            "skills": [],
            "parent_digest": champ_manifest.get("parent_digest"),
            "extra": {
                "operation": "compile_round_products",
                "capability_id": args.capability_id,
                "owner_mode": owner_mode,
                "champion_bank": str(champion),
                "champion_files_digest": champion_digest,
            },
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(product_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        summary[product] = {"dir": str(out_dir), "owner_mode": owner_mode}

    print(json.dumps({"ok": True, "champion_digest": champion_digest, "products": summary}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
