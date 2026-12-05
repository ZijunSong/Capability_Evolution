#!/usr/bin/env python3
"""Round pipeline driver (plan §6.5).

Chains the round artifacts under runs/round_20261202/:

    freeze-panels    — search_dev/probe_dev/decision_dev from the frozen split
    export-schedule  — the 42-global-batch episode_schedule.jsonl
    prepare-launch   — substitute ROUND_* placeholders into a launch config
                       (the frozen source config is never edited) and print
                       the resolved identity digests
    probe            — pre-decision behavior probe from recorded prefixes
    evolve           — one fixed-budget evolution on an explicit adapter+bank
                       pair (wraps rsi evolve with the resolved refs)
    shadow           — §8 bank shadow replay over frozen prefixes
    manifest         — write/verify the cross-round pair_manifest.json

Each subcommand is independently runnable; the intended chain is
freeze-panels → export-schedule → prepare-launch → (launch training via the
entry script) → probe/shadow/manifest at acceptance time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RSI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RSI_ROOT / "src"))

ROUND_ROOT = RSI_ROOT / "runs" / "round_20261202"
PLACEHOLDERS = ("ROUND_INIT_ADAPTER", "ROUND_TRAIN_BANK", "ROUND_OVERLAY_BANK", "ROUND_SCHEDULE", "ROUND_CAPABILITY_ID", "ROUND_TRAIN_ARM", "ROUND_DUMP_ROOT")


def _load_cfg(path: str):
    from rsi.config import load_config

    return load_config(path)


def cmd_freeze_panels(args) -> int:
    from rsi.evaluation.data_prep import load_split_manifests
    from rsi.rounds.panels import freeze_round_panels

    cfg = _load_cfg(args.config)
    manifests = load_split_manifests(cfg)
    out = Path(args.out) if args.out else ROUND_ROOT / "panels" / "round_20261202_panels.json"
    payload = freeze_round_panels(
        manifests=manifests, out_path=out, exclude_task_ids=tuple(args.exclude or ()), domain=args.domain
    )
    print(json.dumps({k: payload[k] for k in ("digest", "source_pool_size", "total_frozen_tasks")}, indent=2))
    for name, panel in payload["panels"].items():
        print(f"  {name}: n={panel['size']} groups={len(panel['groups'])} types={list(panel['type_counts'].items())[:4]}...")
    return 0


def cmd_export_schedule(args) -> int:
    from rsi.rounds.schedule import export_episode_schedule

    cfg = _load_cfg(args.config)
    out = Path(args.out) if args.out else ROUND_ROOT / "schedule" / "episode_schedule.jsonl"
    stats = export_episode_schedule(
        cfg,
        total_batches=int(args.total_batches),
        episodes_per_step=int(args.episodes_per_step),
        out_path=out,
    )
    print(json.dumps({"schedule": str(out), **stats}, indent=2))
    return 0


def cmd_prepare_launch(args) -> int:
    """Substitute the ROUND_* placeholders with resolved paths.

    ``--arm A|B|C`` (plan v2 §5.1 three-arm derivation from the B1 template):
    resolves ROUND_TRAIN_ARM, forces the arm's aux_weight (A = outcome-only
    0.0), and gives each arm its own campaign_id/runs directory so train
    artifacts never collide. ``--batches`` overrides the optimizer budget in
    the launch copy (smoke passes the entry's BATCHES).  Writes are
    idempotent: a byte-identical existing copy is reused (platform retries),
    a drifted copy is a FATAL.
    """
    import hashlib
    import shutil

    import yaml

    from rsi.harness.loader import load_bank_ref
    from rsi.rounds.manifest import sha256_file

    arm = (getattr(args, "arm", "") or "").upper()
    smoke = bool(getattr(args, "smoke", False))
    # Explicit budget flag: the entry always passes its own BATCHES (smoke 2 /
    # formal 21) so the launch copy carries the TRUE optimizer budget instead
    # of the template's hardcoded 21.  r2 smoke postmortem (t-...-k5gjf): the
    # budget override was wired only under --smoke, which the entry never
    # passed, so the launch copy kept max_rollout_batches=21 and the runtime
    # identity asserts died on `21 == 2` 0.5s after prepare-launch.
    batches_flag = getattr(args, "batches", None)
    if arm and arm not in ("A", "B", "C"):
        print(f"FATAL: --arm must be A|B|C, got '{arm}'", file=sys.stderr)
        return 2
    src = Path(args.config)
    raw = yaml.safe_load(src.read_text(encoding="utf-8"))
    resolves = {
        "ROUND_INIT_ADAPTER": args.init_adapter or "",
        "ROUND_TRAIN_BANK": args.bank or "",
        "ROUND_OVERLAY_BANK": args.overlay or "",
        "ROUND_SCHEDULE": args.schedule or "",
        "ROUND_CAPABILITY_ID": args.capability_id or "",
        "ROUND_TRAIN_ARM": arm,
        "ROUND_DUMP_ROOT": "",  # filled below from the derived campaign_id
    }
    needed = [p for p in resolves if p in json.dumps(raw, default=str)]
    missing = [p for p in needed if not resolves[p] and p != "ROUND_DUMP_ROOT"]
    if missing:
        print(f"FATAL: config {src} requires values for {missing} — pass them as flags", file=sys.stderr)
        return 2

    # plan v2 §5.1 arm derivation: per-arm campaign_id + aux_weight routing.
    base_cid = raw.get("campaign_id") or ""
    if arm:
        runs_root = (raw.get("execution") or {}).get("runs_root") or str(RSI_ROOT / "runs")
        cid = f"{base_cid}_smoke_arm{arm.lower()}" if smoke else f"{base_cid}_arm{arm.lower()}"
        raw["campaign_id"] = cid
        dump_root = str(Path(runs_root) / cid / "dump")
        resolves["ROUND_DUMP_ROOT"] = dump_root
        t = raw.setdefault("training", {})
        if arm == "A":
            # template default is the C-arm aux_weight; A is outcome-only
            t["aux_weight"] = 0.0
        hp = t.setdefault("harness_plan", {})
        hp["train_arm"] = arm

    def _sub(obj):
        if isinstance(obj, dict):
            return {k: _sub(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sub(v) for v in obj]
        if isinstance(obj, str):
            for p, v in resolves.items():
                if not v:
                    continue
                if obj == p:
                    return v
                if p == "ROUND_DUMP_ROOT" and obj.startswith(p):
                    return v + obj[len(p):]
        return obj

    # explicit optimizer-budget override (top-level, independent of --arm):
    # smoke passes 2, formal passes 21 — the launch copy must match the entry's
    # BATCHES or the runtime identity asserts are guaranteed to die.
    if batches_flag is not None:
        t = raw.setdefault("training", {})
        t["target_optimizer_steps"] = int(batches_flag)
        t["max_rollout_batches"] = int(batches_flag)

    resolved = _sub(raw)

    def _resolve_ref(ref: str) -> str:
        if not ref:
            return ""
        p = Path(ref)
        if not p.is_absolute():
            p = RSI_ROOT / p
        return str(p)

    identity: dict[str, str] = {}
    for key, ref in (
        ("init_adapter", resolves["ROUND_INIT_ADAPTER"]),
        ("train_bank", resolves["ROUND_TRAIN_BANK"]),
        ("overlay_bank", resolves["ROUND_OVERLAY_BANK"]),
        ("schedule", resolves["ROUND_SCHEDULE"]),
    ):
        if not ref:
            continue
        rp = _resolve_ref(ref)
        if key == "schedule":
            identity[key] = {"path": rp, "sha256": sha256_file(rp)}
        elif key == "init_adapter":
            ap_ = rp if (Path(rp) / "adapter.pt").is_file() else None
            if ap_ is None:
                print(f"FATAL: init adapter ref has no adapter.pt: {rp}", file=sys.stderr)
                return 2
            identity[key] = {"path": rp, "adapter_sha256": sha256_file(Path(rp) / "adapter.pt")}
        else:
            b = load_bank_ref(rp)
            identity[key] = {"path": rp, "bank_digest": b.bank_digest}
    identity["config_sha256"] = hashlib.sha256(json.dumps(resolved, sort_keys=True, default=str).encode()).hexdigest()
    if batches_flag is not None:
        identity["optimizer_budget"] = int(batches_flag)
    if arm:
        identity["train_arm"] = arm
        identity["smoke"] = smoke
        identity["campaign_id"] = resolved.get("campaign_id", "")

    out_dir = Path(args.out_dir) if args.out_dir else ROUND_ROOT / "launch"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_stem = src.stem
    if arm:
        out_stem += f"_{'smoke_' if smoke else ''}arm{arm.lower()}"
    out = out_dir / f"{out_stem}{src.suffix}"
    # r2 smoke postmortem (t-...-k5gjf): deterministic platform retries MUST be
    # able to re-enter prepare-launch — regenerate the resolved copy and
    # byte-compare against whatever is on disk (reuse on identity, FATAL on
    # drift) instead of refusing any pre-existing file.
    new_text = yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True)
    if out.exists() and not args.force:
        existing = out.read_text(encoding="utf-8")
        if existing == new_text:
            print(f"launch copy exists and is byte-identical — idempotent reuse: {out}")
        else:
            print(f"FATAL: launch copy exists and DIFFERS from the regenerated identity "
                  f"(must not be silently overwritten — archive the stale copy or pass --force): {out}",
                  file=sys.stderr)
            return 2
    else:
        out.write_text(new_text, encoding="utf-8")
    print(json.dumps({"launch_config": str(out), "identity": identity}, indent=2))
    return 0


def cmd_probe(args) -> int:
    from rsi.rounds.probe import run_probe, select_probe_prefixes, write_probe_report

    candidates = [json.loads(l) for l in Path(args.prefixes).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not candidates:
        print("FATAL: no probe candidates", file=sys.stderr)
        return 2

    sys.path.insert(0, str(args.bank))
    import importlib.util  # noqa: F401  (importlib.util is a submodule; plain
    # `import importlib` does NOT provide it — this crashed a real probe)

    spec = importlib.util.spec_from_file_location(
        "cap_probe", str(Path(args.bank) / "components" / "finish_owner_gate.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    trigger_fn = mod.capability_applies

    # v3 trigger frame (doc iteration 22): plain_finish restricts the trigger
    # half to states whose RECORDED sampled action decodes to Finish.  The
    # filter module lives next to this script (same sys.path[0] contract the
    # --sample-fn-module import relies on).
    frame_filter = None
    frame_filter_module_name = ""
    if args.trigger_frame == "plain_finish":
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import webshop_probe_sample_fn as _wsf

        frame_filter = _wsf.make_plain_finish_filter()
        frame_filter_module_name = "webshop_probe_sample_fn"
    elif args.trigger_frame == "hint_fired":
        # W2 frame (doc iteration 23 pre-registration): states where the raw
        # rebuild differs from the RECORDED student prompt — a residual W2
        # hint was really injected at this decision.  Sample module is the
        # W2 mirror (plain=raw rebuild, guided=recorded ids); judge stays the
        # frozen v3 judge_fn.
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import webshop_probe_sample_fn_w2 as _wsf2

        frame_filter = _wsf2.make_hint_fired_filter()
        frame_filter_module_name = "webshop_probe_sample_fn_w2"

    selected = select_probe_prefixes(
        trigger_fn=trigger_fn,
        candidates=candidates,
        n_trigger=int(args.n_trigger),
        n_control=int(args.n_control),
        min_tasks=int(args.min_tasks),
        trigger_frame_filter=frame_filter,
        trigger_frame_label=args.trigger_frame,
    )

    if args.dry:
        print(json.dumps({k: selected[k] for k in ("n_trigger_available", "n_control_available", "tasks_covered", "denominator_note")}, indent=2))
        return 0
    if not args.sample_fn_module:
        print("FATAL: --sample-fn-module required for a real probe run (module:function)", file=sys.stderr)
        return 2
    mod_name, fn_name = args.sample_fn_module.split(":")
    sample_fn = getattr(importlib.import_module(mod_name), fn_name)
    judge_fn = getattr(importlib.import_module(args.judge_fn_module), args.judge_fn) if args.judge_fn_module else (lambda c, p, g: bool(p))
    report = run_probe(selected=selected, sample_fn=sample_fn, judge_fn=judge_fn)
    # Persist the plain-rebuild drift ledger from the SAME process that sampled
    # (the ledger lives inside the sample_fn module; reading it from a fresh
    # process — as the entry summary blocks did in v2 — is structurally zero
    # and proved vacuous provenance: t-xqprv printed "0/48" that never measured
    # anything).
    sample_mod = sys.modules.get(mod_name)
    if sample_mod is not None and hasattr(sample_mod, "plain_rebuild_drift"):
        _drift = sample_mod.plain_rebuild_drift()
        report["plain_rebuild_drift_n"] = len(_drift)
        report["plain_rebuild_drift"] = _drift[:50]
    # W2 frame census (军规⑩): the hint-fired filter's ledger lives in the
    # frame module's process — persist it into the report from THIS process,
    # never re-read it from a fresh import (structurally zero, v2 lesson).
    _fmod = sys.modules.get(frame_filter_module_name) if frame_filter_module_name else None
    if _fmod is not None and hasattr(_fmod, "hint_frame_census"):
        report["hint_frame_census"] = _fmod.hint_frame_census()
    out = write_probe_report(report, args.out or (ROUND_ROOT / "probe" / "probe_report.json"))
    print(json.dumps({"report": str(out), "counts": report["counts"], "selection_hint_ok": report["selection_hint_ok"]}, indent=2))
    return 0


def cmd_evolve(args) -> int:
    """One fixed-budget evolution on an explicit adapter+bank pair (plan §6.5).

    Wraps ``rsi.evolution.service.run_evolve`` with the RESOLVED round refs:
    ``--bank`` names the T_r projection bank (A line), ``--adapter`` injects
    the internalized candidate's adapter (B2 line) and ``--parent-bank``
    pins the parent identity.  The result lands beside the round artifacts.
    """
    from rsi.evolution.service import run_evolve

    cfg = _load_cfg(args.config)
    result = run_evolve(
        cfg,
        initial_bank_ref=args.bank or None,
        policy_adapter=args.adapter or None,
        parent_bank=args.parent_bank or None,
    )
    text = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False)
    out = Path(args.out) if args.out else (ROUND_ROOT / "evolve_result.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"evolve result written: {out}")
    return 0 if result.get("ok") else 1


def cmd_manifest(args) -> int:
    from rsi.rounds.manifest import source_tree_digest, write_pair_manifest

    payload = write_pair_manifest(
        args.out or (ROUND_ROOT / "pair_manifest.json"),
        base_model_id=args.base_model_id,
        adapter_path=args.adapter_path,
        adapter_sha256=args.adapter_sha256,
        deploy_bank_path=args.deploy_bank_path,
        deploy_bank_digest=args.deploy_bank_digest,
        teacher_bank_digest=args.teacher_bank_digest,
        runtime_config=args.runtime_config,
        split_digest=args.split_digest,
        schedule_digest=args.schedule_digest,
        source_tree_digest=source_tree_digest(),
        parent_pair=args.parent_pair,
        internalized_capabilities=args.internalized or [],
        runtime_retained_capabilities=args.retained or [],
        training_optimizer_steps=int(args.training_steps),
        cumulative_optimizer_steps=int(args.cumulative_steps),
        lineage=args.lineage,
    )
    print(json.dumps({"pair_manifest": payload["digest"], "path": str(payload.get("schema"))}, indent=2))
    print("written")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("freeze-panels")
    p.add_argument("--config", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--domain", default="alfworld")
    p.set_defaults(fn=cmd_freeze_panels)

    p = sub.add_parser("export-schedule")
    p.add_argument("--config", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--total-batches", type=int, default=42)
    p.add_argument("--episodes-per-step", type=int, default=16)
    p.set_defaults(fn=cmd_export_schedule)

    p = sub.add_parser("prepare-launch")
    p.add_argument("--config", required=True)
    p.add_argument("--init-adapter", default="")
    p.add_argument("--bank", default="")
    p.add_argument("--overlay", default="")
    p.add_argument("--schedule", default="")
    p.add_argument("--capability-id", default="")
    p.add_argument("--arm", default="", help="plan v2 §5.1: derive a per-arm launch (A|B|C) from the B1 template")
    p.add_argument("--smoke", action="store_true", help="rename the campaign under _smoke_arm* (with --arm)")
    p.add_argument("--batches", type=int, default=None,
                   help="override training.target_optimizer_steps/max_rollout_batches "
                        "(the entry passes its own BATCHES: smoke 2 / formal 21)")
    p.add_argument("--out-dir", default="")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_prepare_launch)

    p = sub.add_parser("probe")
    p.add_argument("--bank", required=True)
    p.add_argument("--prefixes", required=True, help="jsonl of {task_id, view, proposal?} candidates")
    p.add_argument("--out", default="")
    p.add_argument("--n-trigger", type=int, default=32)
    p.add_argument("--n-control", type=int, default=16)
    p.add_argument("--min-tasks", type=int, default=8)
    p.add_argument("--trigger-frame", choices=("capability", "plain_finish", "hint_fired"), default="capability",
                   help="trigger frame: capability = every capability_applies state (v2 uniform); "
                        "plain_finish = states whose RECORDED sampled action is a Finish (v3, doc "
                        "iteration 22 — the capability's target states, ~9%% prevalence in the v2 pool); "
                        "hint_fired = states whose RAW rebuild differs from the RECORDED student prompt "
                        "(W2, doc iteration 23 — a residual hint was really injected there)")
    p.add_argument("--sample-fn-module", default="")
    p.add_argument("--judge-fn-module", default="")
    p.add_argument("--judge-fn", default="judge")
    p.add_argument("--dry", action="store_true")
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("evolve")
    p.add_argument("--config", required=True)
    p.add_argument("--bank", default="", help="initial/parent bank ref (the T_r projection input)")
    p.add_argument("--adapter", default="", help="policy adapter ref (internalized candidate, B2 line)")
    p.add_argument("--parent-bank", default="", help="explicit parent bank ref (defaults to --bank)")
    p.add_argument("--out", default="")
    p.set_defaults(fn=cmd_evolve)

    p = sub.add_parser("manifest")
    for f in (
        "base-model-id", "adapter-path", "adapter-sha256", "deploy-bank-path",
        "deploy-bank-digest", "teacher-bank-digest", "runtime-config",
        "split-digest", "schedule-digest", "parent-pair", "lineage",
    ):
        p.add_argument("--" + f, required=(f in {"base-model-id", "adapter-path", "adapter-sha256", "deploy-bank-digest"}), default="")
    p.add_argument("--internalized", nargs="*", default=[])
    p.add_argument("--retained", nargs="*", default=[])
    p.add_argument("--training-steps", type=int, default=0)
    p.add_argument("--cumulative-steps", type=int, default=0)
    p.add_argument("--out", default="")
    p.set_defaults(fn=cmd_manifest)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
