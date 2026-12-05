#!/usr/bin/env python3
"""Compile the WebShop B0 bank products (plan v2 §4.1, WebShop B0 round probe).

B0 needs FOUR runtime compositions off the same champion (bank a691cf12):

- ``full``           — champion verbatim (exists: round_b1_full, digest kept).
- ``w1_only``  (R)   — the champion's RUNTIME INTERCEPTION ONLY: every
  before_model hint of the 3 hint components is compiled to the
  runtime-neutral ViewPatch(changed=False) (appended method override, the
  same technique the B1 residual compile used); the before_finish veto
  branches and BOTH state machines stay byte-identical to the champion.
- ``w2rev``    (R_new) — the champion with EXACTLY TWO hint strings patched
  (the abandonment clauses removed); every other byte identical.
- ``residual_w2rev`` — H0+W2_revised (P3 product): all before_finish neutral
  (the B1 residual scope) + the same two revised hint strings.

Single-variable guarantees asserted at compile time:
  * w1_only vs full: the only source difference is the appended neutral
    override block in the 3 hint files; the 2 veto-only files are
    byte-identical.
  * w2rev vs full: loop_detector.py and stateful_completion_verifier.py
    differ ONLY by the patched substring; the other 3 files byte-identical.
  * residual_w2rev vs full: residual append block + the two patched strings,
    nothing else.

A per-prompt diff record (old/new string per file) is written next to the
banks and re-emitted by --print-diff for provenance.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent

FULL_BANK = RSI_ROOT / "banks/webshop_round_20261203/round_b1_full"
OUT_ROOT = RSI_ROOT / "banks/webshop_round_20261203"

CHAMPION_CLASS_BY_FILE = {
    "completion_gate.py": "CompletionGate",
    "verification_gate.py": "VerificationGate",
    "context_tracker.py": "ContextTracker",
    "loop_detector.py": "LoopDetector",
    "stateful_completion_verifier.py": "StatefulCompletionVerifier",
}

# The 3 hint components (W2 scope).  VerificationGate/CompletionGate have no
# hint code (before_model returns ViewPatch(changed=False) already) and stay
# untouched in w1_only.
HINT_FILES = {
    "loop_detector.py": "LoopDetector",
    "context_tracker.py": "ContextTracker",
    "stateful_completion_verifier.py": "StatefulCompletionVerifier",
}

W1_ONLY_APPEND_TEMPLATE = """

# --- COMPILED W1-ONLY (WebShop B0, plan v2 §4.1) ---
# This component's before_model hint (the W2 scope) is REMOVED for the R arm
# of the B0 round probe: the method is compiled to the runtime-neutral result.
# The component's before_finish veto branches (the W1 scope) and the state
# machine feeding them are RETAINED byte-identical to the champion.
def _w1_only_neutral_before_model(self, view, api):
    from rsi.harness.component import ViewPatch

    return ViewPatch(changed=False)

{cls}.before_model = _w1_only_neutral_before_model
del _w1_only_neutral_before_model
"""

RESIDUAL_APPEND_TEMPLATE = """

# --- COMPILED RESIDUAL (WebShop B0 residual_w2rev, plan v2 §4.1/§4.2) ---
# The W1 "defer finish while no purchase is confirmed" scope is REMOVED from
# this champion component: every before_finish branch returns the
# runtime-neutral result.  The before_model hints carry the REVISED W2 text
# (abandonment clauses removed, plan v2 §4.1 single-variable patch).
def _residual_neutral_before_finish(self, action, view, api):
    return FinishEffect(block=False)

{cls}.before_finish = _residual_neutral_before_finish
del _residual_neutral_before_finish
"""

# The TWO patched strings (the ONLY text change of W2_revised).  Keys are the
# file, values (old, new).  Each old string must occur EXACTLY ONCE in its
# file — asserted at compile time.
W2REV_PATCHES: dict[str, tuple[str, str]] = {
    "loop_detector.py": (
        "The item may not be available or the search terms are incorrect. "
        "Please try a different approach or conclude that the task is impossible.",
        "The search terms may be incorrect. Please try a different approach.",
    ),
    "stateful_completion_verifier.py": (
        "Re-evaluate the search terms or consider that the item may not be available.",
        "Re-evaluate the search terms.",
    ),
}


def _bank_digest(bank_dir: Path) -> str:
    sys.path.insert(0, str(RSI_ROOT / "src"))
    from rsi.harness.loader import load_bank_ref

    return load_bank_ref(str(bank_dir)).bank_digest


def _rewrite_bank_id(manifest_path: Path, bank_id: str, round_tag: str, champion_digest: str, scope: str) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["bank_id"] = bank_id
    extra = data.get("extra") or {}
    extra.update(
        {
            "round_product": bank_id,
            "round_tag": round_tag,
            "source_champion_digest": champion_digest,
            "compiled_scope": scope,
        }
    )
    data["extra"] = extra
    manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _copy_full(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    # never copy __pycache__ (stale bytecode must never ship with a bank)
    shutil.copytree(FULL_BANK, out_dir, ignore=shutil.ignore_patterns("__pycache__"))


def _apply_w2rev_patch(out_dir: Path) -> None:
    for fname, (old, new) in W2REV_PATCHES.items():
        f = out_dir / "components" / fname
        src = f.read_text(encoding="utf-8")
        n = src.count(old)
        if n != 1:
            raise SystemExit(f"FATAL: {fname} expected the abandonment clause exactly once, found {n}")
        f.write_text(src.replace(old, new), encoding="utf-8")


def _compile_w1_only(out_dir: Path, round_tag: str, champion_digest: str) -> None:
    _copy_full(out_dir)
    for fname, cls in HINT_FILES.items():
        f = out_dir / "components" / fname
        src = f.read_text(encoding="utf-8")
        if src.count("def before_model") != 1:
            raise SystemExit(f"FATAL: {fname} does not contain exactly one def before_model")
        f.write_text(src + W1_ONLY_APPEND_TEMPLATE.format(cls=cls), encoding="utf-8")
    _rewrite_bank_id(
        out_dir / "manifest.json", "webshop_round_b0_w1_only", round_tag, champion_digest,
        "W2 before_model hints compiled to neutral (3 hint components); W1 before_finish vetoes retained verbatim",
    )


def _compile_w2rev(out_dir: Path, round_tag: str, champion_digest: str) -> None:
    _copy_full(out_dir)
    _apply_w2rev_patch(out_dir)
    _rewrite_bank_id(
        out_dir / "manifest.json", "webshop_round_b0_w2rev", round_tag, champion_digest,
        "W2 hint text revised (2 abandonment clauses removed, single-variable patch); everything else verbatim champion",
    )


def _compile_residual_w2rev(out_dir: Path, round_tag: str, champion_digest: str) -> None:
    _copy_full(out_dir)
    for fname, cls in CHAMPION_CLASS_BY_FILE.items():
        f = out_dir / "components" / fname
        src = f.read_text(encoding="utf-8")
        if src.count("def before_finish") != 1:
            raise SystemExit(f"FATAL: {fname} does not contain exactly one def before_finish")
        f.write_text(src + RESIDUAL_APPEND_TEMPLATE.format(cls=cls), encoding="utf-8")
    _apply_w2rev_patch(out_dir)
    _rewrite_bank_id(
        out_dir / "manifest.json", "webshop_round_b0_residual_w2rev", round_tag, champion_digest,
        "H0+W2_revised (P3): all before_finish neutral (B1 residual scope) + revised W2 hint text",
    )


def _strip_append(src: str, marker: str) -> str:
    idx = src.find(marker)
    if idx < 0:
        raise SystemExit(f"FATAL: append marker {marker!r} not found")
    return src[:idx].rstrip("\n") + "\n"


def _assert_single_variable(w1_only: Path, w2rev: Path, residual_w2rev: Path, full: Path) -> dict:
    """Byte-level single-variable audits.  Any drift outside the declared
    scope is a FATAL (the arms must differ by exactly the declared text)."""
    report: dict = {"w1_only": {}, "w2rev": {}, "residual_w2rev": {}}

    def rd(bank: Path, fname: str) -> str:
        return (bank / "components" / fname).read_text(encoding="utf-8")

    # w1_only: veto-only files byte-identical; hint files differ only by the
    # appended W1_ONLY block.
    for fname in CHAMPION_CLASS_BY_FILE:
        a, b = rd(w1_only, fname), rd(full, fname)
        if fname in HINT_FILES:
            a_stripped = _strip_append(a, "# --- COMPILED W1-ONLY")
            report["w1_only"][fname] = "append_only" if a_stripped == b else "DRIFT"
            if a_stripped != b:
                raise SystemExit(f"FATAL: w1_only {fname} drifted beyond the appended block")
        else:
            report["w1_only"][fname] = "identical" if a == b else "DRIFT"
            if a != b:
                raise SystemExit(f"FATAL: w1_only veto-only file {fname} is not byte-identical to full")

    # w2rev: only the 2 patched files differ, and ONLY by the patched substring.
    for fname in CHAMPION_CLASS_BY_FILE:
        a, b = rd(w2rev, fname), rd(full, fname)
        if fname in W2REV_PATCHES:
            old, new = W2REV_PATCHES[fname]
            if b.replace(old, new) != a:
                raise SystemExit(f"FATAL: w2rev {fname} differs beyond the declared substring patch")
            report["w2rev"][fname] = "patched_substring"
        else:
            if a != b:
                raise SystemExit(f"FATAL: w2rev unpatched file {fname} is not byte-identical to full")
            report["w2rev"][fname] = "identical"

    # residual_w2rev: hint files = patch + (for veto files) residual append.
    for fname, cls in CHAMPION_CLASS_BY_FILE.items():
        a, b = rd(residual_w2rev, fname), rd(full, fname)
        stripped = _strip_append(a, "# --- COMPILED RESIDUAL (WebShop B0")
        if fname in W2REV_PATCHES:
            old, new = W2REV_PATCHES[fname]
            if b.replace(old, new) != stripped:
                raise SystemExit(f"FATAL: residual_w2rev {fname} drifted beyond patch+append scope")
        elif stripped != b:
            raise SystemExit(f"FATAL: residual_w2rev {fname} drifted beyond the appended block")
        report["residual_w2rev"][fname] = "patch+append" if fname in W2REV_PATCHES else "append_only"
    return report


def _diff_record() -> dict:
    return {
        "schema": "webshop_b0_w2rev_prompt_diff_v1",
        "principle": "remove ONLY the abandonment clauses; triggers/injection/state machine/other wording untouched; W1 veto block_reason text NOT touched",
        "patches": {
            fname: {"old": old, "new": new}
            for fname, (old, new) in W2REV_PATCHES.items()
        },
        "untouched_hint": {
            "context_tracker.py": "Recent execution error detected. Ensure all task constraints are met before attempting to finish."
        },
    }


_BEHAVIOR_SMOKE = r"""
import sys
sys.path.insert(0, {src_root!r})
import importlib.util, json
from rsi.contracts.action import ToolCall, Finish
from rsi.contracts.observation import Observation, ObservationProvenance
from rsi.contracts.events import Event, EventKind, Visibility
from rsi.harness.component import PublicView
from rsi.contracts.task import PublicTask

bank_dir = {bank_dir!r}
mode = {mode!r}

def make_view():
    # one-event history: LoopDetector's before_finish reads len(view.history)
    ev = Event(
        event_id="s1", order=1, component_id="h0", event_kind=EventKind.TOOL_CALL,
        pre_state_digest="p", post_state_digest="q",
        action=ToolCall(name="search", arguments={{"q": "x"}}),
        observation=Observation(content="results", ok=True,
                                provenance=ObservationProvenance(source_tool="search", source_ref="r")),
        visibility=Visibility.STUDENT,
    )
    return PublicView(
        task=PublicTask(task_id="t", domain="webshop", instruction="i", group_id="g"),
        tool_catalog=(), history=(ev,), remaining_action_budget=10,
    )

from rsi.harness.loader import load_bank_ref
bank = load_bank_ref(bank_dir)
print("digest", bank.bank_digest[:16], "components", [c.manifest.id for c in bank.components])

def load_comp(fname, cls_name):
    spec = importlib.util.spec_from_file_location("c_" + fname[:-3], bank_dir + "/components/" + fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, cls_name)

def searches_state(cls, n):
    inst = cls()
    inst.initialize(None)
    for _ in range(n):
        inst.after_proposal(ToolCall(name="search", arguments={{"q": "x"}}), None, None)
    return inst

def source_of(fname):
    return open(bank_dir + "/components/" + fname).read()

if mode == "w1_only":
    # 1) the neutral override is appended in every hint file (dead original
    #    bodies stay in source — the residual compile uses the same pattern;
    #    the class-attribute assignment wins at runtime)
    for f in {hint_files!r}:
        src_f = source_of(f)
        assert "COMPILED W1-ONLY" in src_f, f
        assert ".before_model = _w1_only_neutral_before_model" in src_f, f
    # 2) state machines still drive: 3 searches -> before_model silent,
    #    before_finish veto still fires where the champion vetoes
    LD = load_comp("loop_detector.py", "LoopDetector")
    inst = searches_state(LD, 3)
    patch = inst.before_model(None, None)
    assert not patch.changed and not (patch.append_instructions or ""), patch
    SCV = load_comp("stateful_completion_verifier.py", "StatefulCompletionVerifier")
    inst = searches_state(SCV, 3)
    assert not inst.before_model(None, None).changed
    eff = inst.before_finish(Finish(answer=None), make_view(), None)
    assert eff.block is True, "W1 veto must SURVIVE the W2 neutralization"
    CT = load_comp("context_tracker.py", "ContextTracker")
    inst = CT(); inst.initialize(None)
    assert not inst.before_model(None, None).changed
    # 3) LoopDetector's own veto path survives too
    inst = searches_state(LD, 3)
    eff = inst.before_finish(Finish(answer=None), make_view(), None)
    assert eff.block is True, eff
    print("w1_only smoke OK: hints silent, vetoes alive")
elif mode == "w2rev":
    LD = load_comp("loop_detector.py", "LoopDetector")
    src = source_of("loop_detector.py")
    assert "conclude that the task is impossible" not in src
    assert "The item may not be available" not in src
    assert "The search terms may be incorrect. Please try a different approach." in src
    inst = searches_state(LD, 3)
    patch = inst.before_model(None, None)
    txt = patch.append_instructions or ""
    assert "may be incorrect" in txt and "impossible" not in txt and "may not be available" not in txt, txt
    SCV = load_comp("stateful_completion_verifier.py", "StatefulCompletionVerifier")
    inst = searches_state(SCV, 3)
    txt2 = inst.before_model(None, None).append_instructions or ""
    assert txt2.endswith("Re-evaluate the search terms."), txt2
    assert "may not be available" not in txt2, txt2
    # veto still alive in w2rev (it is the champion verbatim except text)
    eff = SCV().before_finish if False else None
    inst = searches_state(SCV, 3)
    eff = inst.before_finish(Finish(answer=None), make_view(), None)
    assert eff.block is True, eff
    print("w2rev smoke OK: revised text live, abandonment clauses gone, veto alive")
elif mode == "residual_w2rev":
    SCV = load_comp("stateful_completion_verifier.py", "StatefulCompletionVerifier")
    inst = searches_state(SCV, 3)
    txt = inst.before_model(None, None).append_instructions or ""
    assert "may not be available" not in txt and "Re-evaluate the search terms." in txt, txt
    eff = inst.before_finish(Finish(answer=None), make_view(), None)
    assert eff.block is False, "residual scope must be neutral"
    LD = load_comp("loop_detector.py", "LoopDetector")
    inst = searches_state(LD, 3)
    assert inst.before_finish(Finish(answer=None), make_view(), None).block is False
    print("residual_w2rev smoke OK: revised hints live, all vetoes neutral")
elif mode == "full":
    LD = load_comp("loop_detector.py", "LoopDetector")
    inst = searches_state(LD, 3)
    txt = inst.before_model(None, None).append_instructions or ""
    assert "conclude that the task is impossible" in txt, "full must keep the ORIG hint text"
    eff = inst.before_finish(Finish(answer=None), make_view(), None)
    assert eff.block is True
    print("full smoke OK: orig hint text + veto alive (champion identity)")
"""


def _behavior_smoke(products: dict[str, Path]) -> None:
    src_root = str(RSI_ROOT / "src")
    for mode, d in products.items():
        code = _BEHAVIOR_SMOKE.format(
            src_root=src_root, bank_dir=str(d), mode=mode,
            hint_files=list(HINT_FILES),
        )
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
    ap.add_argument("--full-bank", default=str(FULL_BANK))
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--round-tag", default="round_b0_webshop9b_20261205")
    ap.add_argument("--print-diff", action="store_true")
    args = ap.parse_args()

    full_bank = Path(args.full_bank)
    out_root = Path(args.out_root)
    champion_digest = _bank_digest(full_bank)
    print(f"full/champion digest: {champion_digest[:16]}")

    w1_only = out_root / "round_b0_w1_only"
    w2rev = out_root / "round_b0_w2rev"
    residual_w2rev = out_root / "round_b0_residual_w2rev"

    _compile_w1_only(w1_only, args.round_tag, champion_digest)
    _compile_w2rev(w2rev, args.round_tag, champion_digest)
    _compile_residual_w2rev(residual_w2rev, args.round_tag, champion_digest)

    audit = _assert_single_variable(w1_only, w2rev, residual_w2rev, full_bank)
    print(json.dumps({"single_variable_audit": audit}, indent=2))

    _behavior_smoke({"full": full_bank, "w1_only": w1_only, "w2rev": w2rev, "residual_w2rev": residual_w2rev})

    digests = {
        "full": champion_digest[:16],
        "w1_only": _bank_digest(w1_only)[:16],
        "w2rev": _bank_digest(w2rev)[:16],
        "residual_w2rev": _bank_digest(residual_w2rev)[:16],
    }

    diff = _diff_record()
    diff["digests"] = digests
    diff["single_variable_audit"] = audit
    diff_fp = out_root / "b0_w2rev_prompt_diff.json"
    diff_fp.write_text(json.dumps(diff, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.print_diff:
        print(json.dumps(diff, indent=2, ensure_ascii=False))
    print(f"diff record -> {diff_fp}")
    print(json.dumps({"digests": digests}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
