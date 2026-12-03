#!/usr/bin/env python3
"""Compile the WebShop round-B1 bank products (plan §4.2, WebShop B line).

From the first-generation WebShop 9B champion (bank a691cf12, 5 components,
whose before_finish vetoes produce the +25.02pp runtime gain):

- ``full``     — the champion bank copied VERBATIM (manifest untouched, so
  the digest is the champion digest; the ablation reference M_0+E_1).
- ``residual`` — the deployment product R_r: EVERY ``before_finish`` branch
  of all five champion components is compiled to the runtime-neutral result
  (appended method override at module scope); the champion's before_model
  hints (loop / error guidance, the W2 loop scope) are RETAINED untouched.
- ``overlay``  — the hint-only training product: a single new component
  compiled from ``banks/templates/webshop_finish_owner_gate.py.template``
  (CAPABILITY_ID=finish_clear_pending + pure capability_applies), no veto
  duty.

The champion is FIVE components doing overlapping finish-veto jobs, so — as
in the ALFWorld B1 — the split is by MUTUALLY EXCLUSIVE DECISION SCOPE
("defer finish while no purchase is confirmed" vs everything else), not by
file or component count.

Behavior smoke runs at the end (fresh interpreters): the residual must NOT
block any finish, the overlay must hint exactly on trigger views and never
block, the full copy must keep the champion digest.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent

CHAMPION_CLASS_BY_FILE = {
    "completion_gate.py": "CompletionGate",
    "verification_gate.py": "VerificationGate",
    "context_tracker.py": "ContextTracker",
    "loop_detector.py": "LoopDetector",
    "stateful_completion_verifier.py": "StatefulCompletionVerifier",
}

RESIDUAL_APPEND_TEMPLATE = """

# --- COMPILED RESIDUAL (WebShop round B1, plan §4.2/§5.1) ---
# The W1 "defer finish while no purchase is confirmed" scope is REMOVED from
# this champion component: every before_finish branch returns the
# runtime-neutral result.  The component's before_model hints (loop / error
# guidance — the W2 loop scope) are RETAINED untouched.
def _residual_neutral_before_finish(self, action, view, api):
    return FinishEffect(block=False)

{cls}.before_finish = _residual_neutral_before_finish
del _residual_neutral_before_finish
"""

TEMPLATE_PATH = RSI_ROOT / "banks" / "templates" / "webshop_finish_owner_gate.py.template"


def _bank_digest(bank_dir: Path) -> str:
    """Bank digest exactly as the loader computes it (manifest + sources)."""
    sys.path.insert(0, str(RSI_ROOT / "src"))
    from rsi.harness.loader import load_bank_ref

    return load_bank_ref(str(bank_dir)).bank_digest


def _rewrite_bank_id(manifest_path: Path, bank_id: str, round_tag: str, champion_digest: str) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["bank_id"] = bank_id
    extra = data.get("extra") or {}
    extra.update(
        {
            "round_product": bank_id,
            "round_tag": round_tag,
            "source_champion_digest": champion_digest,
            "compiled_scope": "W1 finish_clear_pending veto scope removed (all before_finish -> neutral); W2 loop hints retained",
        }
    )
    data["extra"] = extra
    manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _compile_residual(champion_dir: Path, out_dir: Path, round_tag: str, champion_digest: str) -> list[str]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(champion_dir, out_dir)
    touched = []
    for fname, cls in CHAMPION_CLASS_BY_FILE.items():
        f = out_dir / "components" / fname
        src = f.read_text(encoding="utf-8")
        if src.count("def before_finish") != 1:
            raise SystemExit(f"FATAL: {fname} does not contain exactly one def before_finish")
        if f"class {cls}" not in src:
            raise SystemExit(f"FATAL: {fname} does not define class {cls}")
        f.write_text(src + RESIDUAL_APPEND_TEMPLATE.format(cls=cls), encoding="utf-8")
        touched.append(fname)
    _rewrite_bank_id(out_dir / "manifest.json", "webshop_round_b1_residual", round_tag, champion_digest)
    return touched


def _compile_overlay(out_dir: Path, round_tag: str, champion_digest: str) -> None:
    # Filename pinned by cmd_probe (run_round_pipeline): it loads
    # <overlay>/components/finish_owner_gate.py for the trigger predicate.
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "components").mkdir(parents=True)
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    (out_dir / "components" / "finish_owner_gate.py").write_text(template, encoding="utf-8")
    manifest = {
        "schema_version": "rsi_bank_manifest_v1",
        "bank_id": "webshop_round_b1_overlay",
        "components": [
            {
                "id": "finish_owner_gate",
                "entrypoint": "components.finish_owner_gate:WebshopFinishOwnerGate",
                "files": ["components/finish_owner_gate.py"],
                "hook_order": 100,
                "provenance": {
                    "round_tag": round_tag,
                    "source_champion_digest": champion_digest,
                    "capability_id": "finish_clear_pending",
                    "evidence": (
                        "seed17 formal eval: minimal 332/500 unpurchased-finish episode ends; "
                        "champion deployment 311 finish-veto blocks, purchases 160->367 (+25.02pp)"
                    ),
                },
            }
        ],
        "extra": {
            "round_product": "webshop_round_b1_overlay",
            "round_tag": round_tag,
            "compiled_scope": "hint-only overlay (before_model guidance, no veto duty)",
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


_SMOKE = r"""
import sys
sys.path.insert(0, {src_root!r})
bank_dir = {bank_dir!r}
mode = {mode!r}

import importlib.util
spec = importlib.util.spec_from_file_location("bank_manifest", bank_dir + "/manifest.json")

from rsi.harness.loader import load_bank_ref
bank = load_bank_ref(bank_dir)
print("digest", bank.bank_digest[:16], "components", [c.manifest.id for c in bank.components])

if mode == "residual":
    import importlib.util
    from rsi.contracts.action import Finish
    for fname, cls_name in {classes!r}.items():
        spec = importlib.util.spec_from_file_location("resid_" + fname[:-3], bank_dir + "/components/" + fname)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        inst = getattr(mod, cls_name)()
        eff = inst.before_finish(Finish(answer=None), None, None)
        assert eff.block is False, (fname, eff)
    print("residual smoke OK: all 5 before_finish neutral")
elif mode == "overlay":
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ovl_finish_owner_gate", bank_dir + "/components/finish_owner_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.CAPABILITY_ID == "finish_clear_pending"
    assert getattr(mod, "OWNER_MODE", None) == "overlay", "module-level OWNER_MODE missing"
    from rsi.contracts.action import Finish
    from rsi.harness.component import PublicView
    from rsi.contracts.task import PublicTask
    from rsi.contracts.events import Event, EventKind, Visibility
    from rsi.contracts.action import ToolCall
    from rsi.contracts.observation import Observation, ObservationProvenance

    def make_view(events):
        return PublicView(
            task=PublicTask(task_id="t", domain="webshop", instruction="i need a shampoo", group_id="g"),
            tool_catalog=(),
            history=tuple(events),
            remaining_action_budget=10,
        )

    # trigger view: no purchase in history -> applies, hint injected, no block
    v_trigger = make_view(())
    assert mod.capability_applies(v_trigger) is True
    gate = mod.WebshopFinishOwnerGate()
    patch = gate.before_model(v_trigger, None)
    assert patch.changed and mod._FINISH_CLEAR_PENDING_GUIDANCE in (patch.append_instructions or "")
    eff = gate.before_finish(Finish(answer=None), v_trigger, None)
    assert eff.block is False
    # control view: an executed buy-now click -> does not apply, no hint
    ev = Event(
        event_id="x1", order=1, component_id="h0", event_kind=EventKind.TOOL_CALL,
        pre_state_digest="p", post_state_digest="q",
        action=ToolCall(name="click", arguments={{"text": "buy now"}}),
        observation=Observation(content="done page", ok=True,
                                provenance=ObservationProvenance(source_tool="click", source_ref="r")),
        visibility=Visibility.STUDENT,
    )
    v_control = make_view([ev])
    assert mod.capability_applies(v_control) is False
    patch2 = gate.before_model(v_control, None)
    assert not patch2.changed
    # dict-candidate form (probe path): the same events serialized via
    # to_json, as the probe jsonl ships them — the predicate must agree.
    assert mod.capability_applies({{"task_id": "t", "events": []}}) is True
    assert mod.capability_applies({{"task_id": "t", "events": [ev.to_json()]}}) is False
    print("overlay smoke OK: trigger hint + control silent + no veto + dict-view agrees")
elif mode == "full":
    print("full smoke OK: loads with champion component set")
"""


def _behavior_smoke(products: dict[str, Path], classes: dict[str, str]) -> None:
    src_root = str(RSI_ROOT / "src")
    for mode, d in products.items():
        code = _SMOKE.format(src_root=src_root, bank_dir=str(d), mode=mode, classes=classes)
        r = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": src_root},
        )
        if r.returncode != 0:
            raise SystemExit(f"FATAL: behavior smoke failed for {mode}:\n{r.stdout}\n{r.stderr}")
        print(f"  smoke[{mode}]: {r.stdout.strip().splitlines()[-1]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--champion-bank",
        default=str(
            RSI_ROOT
            / "runs/e1_webshop_9b_trace_r11/candidates/"
            "bd397b10f7984c02d9e80b4f3179c26316f13097006cc92d2ec6544194d6a89e/bank"
        ),
    )
    ap.add_argument("--out-root", default=str(RSI_ROOT / "banks" / "webshop_round_20261203"))
    ap.add_argument("--round-tag", default="round_b1_webshop9b_20261203")
    args = ap.parse_args()

    champion = Path(args.champion_bank)
    out_root = Path(args.out_root)
    champion_digest = _bank_digest(champion)
    print(f"champion digest: {champion_digest[:16]}")

    full = out_root / "round_b1_full"
    residual = out_root / "round_b1_residual"
    overlay = out_root / "round_b1_overlay"

    if full.exists():
        shutil.rmtree(full)
    shutil.copytree(champion, full)
    _compile_residual(champion, residual, args.round_tag, champion_digest)
    _compile_overlay(overlay, args.round_tag, champion_digest)

    full_digest = _bank_digest(full)
    if full_digest != champion_digest:
        raise SystemExit(f"FATAL: full copy digest drifted: {full_digest[:16]} != {champion_digest[:16]}")
    print(f"full digest preserved: {full_digest[:16]}")

    _behavior_smoke({"full": full, "residual": residual, "overlay": overlay}, CHAMPION_CLASS_BY_FILE)

    digests = {m: _bank_digest(d)[:16] for m, d in (("full", full), ("residual", residual), ("overlay", overlay))}
    print(json.dumps({"digests": digests, "out_root": str(out_root)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
