#!/usr/bin/env python3
"""E2 screen verifier — rescue edition (2026-11-28).

Mirrors the pre-registered §6.1 verifier embedded in
scripts/entry_e2_screen_8gpu_20261127_r1.sh (STAGE 8 PYVERIFY block), but runs
TORCH-FREE on the local debug box against the formal queue artifacts, for the
eval-parallel rescue path (hkoeq was killed after its serial panel eval
stalled; both arms' eval artifacts were produced by
entry_e2_eval_parallel_8gpu_20261128_r1.sh jobs instead).

Same checks, same names, same thresholds (pre-registered — do not relax):
  - eval artifacts ok=true, 96 tasks, identical paired sets, non-synthetic
  - A2 − A0 paired success delta ≥ +3pp
  - ≥1 task family failure rate strictly down
  - A2 truncation rate up ≤ 2pp
  - train_result ok for both arms, 10 batches consumed
  - A2 adapter ≠ A0; same init adapter digest; A2 d_bank > 0 somewhere

Writes the same runs/e2_screen_verdict.json the original entry would have
written (downstream gate logic reads `ok`), plus a provenance block recording
the rescue context. rc=0 only if every gate holds.

Fixture mode (--fixture pos|neg --fixture-dir DIR) builds a synthetic runs
tree and runs the same checks — used to validate the verifier itself before
it touches real artifacts (same method as the E2 precheck fixtures).
"""
import argparse
import glob
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

EXPECTED_TASKS = 96
EXPECTED_BATCHES = 10
DEFAULT_MANIFEST = "/mnt/songzijun/Capability_Evolution/RSI/data/splits/e2_dev_panel_96_manifest.json"
# campaign directory names (2026-11-28 parametrization for the λ=0.01 re-screen;
# defaults keep the original E2 behavior byte-identical)
DEFAULT_A0_CID = "eval_e2_dev_a0_r1"
DEFAULT_A2_CID = "eval_e2_dev_a2_r1"
DEFAULT_A0_TRAIN_CID = "harnessopd_adv_alfworld_e2_a0_r1"
DEFAULT_A2_TRAIN_CID = "harnessopd_adv_alfworld_e2_a2_r1"


def load_panel_ids(manifest_path: str, role: str = "weight_dev"):
    """96 pre-registered panel task ids from the frozen manifest (digest
    b188a57f..., fixed before any eval ran)."""
    m = json.loads(Path(manifest_path).read_text())
    ids = []
    for asg in m["manifests"]["alfworld"]["assignments"]:
        if asg.get("role") == role:
            ids.extend(asg.get("task_ids") or [])
    return ids


def fam(task_id):
    parts = task_id.split("/")
    return parts[3].split("-")[0] if len(parts) > 3 else "?"


def build_verdict(runs_root: Path, manifest_path=DEFAULT_MANIFEST, rescue_jobs=None, rescue_note="",
                  a0_cid=DEFAULT_A0_CID, a2_cid=DEFAULT_A2_CID,
                  a0_train_cid=DEFAULT_A0_TRAIN_CID, a2_train_cid=DEFAULT_A2_TRAIN_CID,
                  expected_tasks=EXPECTED_TASKS, expected_batches=EXPECTED_BATCHES,
                  a0_batches=None, mode="rescue-eval-parallel"):
    """Run all pre-registered checks under runs_root; return (verdict, rc).

    NOTE (2026-11-28 manifest-authoritative gap): the eval configs carry
    suite.split_manifest but NOT suite.manifest_is_authoritative, so BOTH the
    serial and parallel eval paths fell back to provider.public_tasks() and
    evaluated the FULL weight_dev pool (788 tasks) instead of the 96-task
    panel.  The pre-registered §6.1 gate is therefore applied to the frozen
    96-task panel subset (task ids fixed by the manifest before any eval ran
    — filtering post hoc to a pre-registered id list is not result-shopping);
    the full-pool numbers are recorded as a higher-powered secondary read.
    Both arms ran the identical 788-task enumeration under identical configs,
    so the paired comparison stays internally consistent."""
    verdict = {"ok": False, "checks": [], "paired": {}}
    if a0_batches is None:
        a0_batches = expected_batches

    def check(name, cond, detail=""):
        verdict["checks"].append({"name": name, "ok": bool(cond), "detail": str(detail)[:400]})
        print(("  PASS " if cond else "  FAIL ") + name + (" | " + str(detail)[:200] if detail else ""))
        return bool(cond)

    def load_eval(arm):
        cid = a0_cid if arm == "a0" else a2_cid
        files = sorted(glob.glob(str(runs_root / cid / "eval" / "eval_*.json")))
        if not files:
            raise FileNotFoundError(f"no eval output under {cid}")
        return json.loads(Path(files[-1]).read_text())

    def load_train(cid):
        return json.loads((runs_root / cid / "train" / "train_result.json").read_text())

    ok = True
    try:
        ev0, ev2 = load_eval("a0"), load_eval("a2")
    except Exception as e:  # noqa: BLE001
        print("FATAL: eval artifacts missing:", repr(e))
        verdict["fatal"] = f"eval artifacts missing: {e!r}"
        return verdict, 1

    # schema verified 2026-11-27 against real alfworld eval artifacts
    # (runs/e1_alfworld_*_pair/eval/*.json): per_task lives at result.per_task.
    pt0 = (ev0.get("result") or {}).get("per_task") or {}
    pt2 = (ev2.get("result") or {}).get("per_task") or {}
    ok &= check("A0 eval artifact ok=true", ev0.get("ok") is True, ev0.get("ok"))
    ok &= check("A2 eval artifact ok=true", ev2.get("ok") is True, ev2.get("ok"))
    # artifact size is recorded (788 under the full-pool fallback), NOT gated —
    # the gate is the pre-registered 96-task panel subset below.
    verdict["artifact_task_counts"] = {"a0": len(pt0), "a2": len(pt2)}
    try:
        panel_ids = load_panel_ids(manifest_path)
    except Exception as e:  # noqa: BLE001
        print("FATAL: panel manifest unreadable:", repr(e))
        verdict["fatal"] = f"panel manifest unreadable: {e!r}"
        return verdict, 1
    ok &= check(f"panel manifest has {expected_tasks} ids", len(panel_ids) == expected_tasks, len(panel_ids))
    ok &= check("A0 covers all 96 panel ids", all(t in pt0 for t in panel_ids),
                f"missing={sorted(set(panel_ids) - set(pt0))[:5]}")
    ok &= check("A2 covers all 96 panel ids", all(t in pt2 for t in panel_ids),
                f"missing={sorted(set(panel_ids) - set(pt2))[:5]}")
    common = sorted(t for t in panel_ids if t in pt0 and t in pt2)
    ok &= check(f"paired panel subset complete ({expected_tasks})", len(common) == expected_tasks, len(common))
    ok &= check("evals non-synthetic",
                not (ev0.get("result") or {}).get("suite", {}).get("synthetic", False)
                and not (ev2.get("result") or {}).get("suite", {}).get("synthetic", False))

    s0 = {t: bool(pt0[t].get("success")) for t in common}
    s2 = {t: bool(pt2[t].get("success")) for t in common}
    wins_a2 = sum(1 for t in common if s2[t] and not s0[t])
    wins_a0 = sum(1 for t in common if s0[t] and not s2[t])
    delta = (sum(s2.values()) - sum(s0.values())) / len(common) if common else 0.0
    verdict["paired"] = {
        "a0_success_rate": sum(s0.values()) / len(common) if common else 0.0,
        "a2_success_rate": sum(s2.values()) / len(common) if common else 0.0,
        "delta_pp": delta * 100, "a2_only_wins": wins_a2, "a0_only_wins": wins_a0,
    }
    print(f"  paired: A0={verdict['paired']['a0_success_rate']:.4f} "
          f"A2={verdict['paired']['a2_success_rate']:.4f} "
          f"delta={delta * 100:+.2f}pp | A2-only wins {wins_a2} vs A0-only wins {wins_a0}")
    ok &= check("A2 − A0 ≥ +3pp (pre-registered)", delta >= 0.03, f"{delta * 100:+.2f}pp")

    fams = defaultdict(lambda: [0, 0, 0])  # [n, fails0, fails2]
    for t in common:
        f = fam(t)
        fams[f][0] += 1
        fams[f][1] += (not s0[t])
        fams[f][2] += (not s2[t])
    fam_improved = {f: (v[2] < v[1]) for f, v in fams.items()}
    verdict["paired"]["families"] = {f: {"n": v[0], "a0_fails": v[1], "a2_fails": v[2]}
                                     for f, v in sorted(fams.items())}
    ok &= check("≥1 family failure rate strictly down", any(fam_improved.values()),
                {f: f"{v[1]}->{v[2]}" for f, v in sorted(fams.items())})

    tr0 = sum(1 for t in common if pt0[t].get("terminated_reason") == "max_actions")
    tr2 = sum(1 for t in common if pt2[t].get("terminated_reason") == "max_actions")
    verdict["paired"]["truncation"] = {"a0": tr0 / len(common) if common else 0.0,
                                       "a2": tr2 / len(common) if common else 0.0}
    ok &= check("A2 truncation rate up ≤ 2pp",
                (tr2 - tr0) / len(common) <= 0.02 if common else False,
                f"{tr0}/{len(common)} -> {tr2}/{len(common)}")

    # record-only secondary read: the full weight_dev pool the eval actually
    # ran (788 tasks) — higher power, NOT part of the pre-registered gate.
    fp_common = sorted(set(pt0) & set(pt2))
    if len(fp_common) > len(common):
        f_s0 = sum(1 for t in fp_common if bool(pt0[t].get("success")))
        f_s2 = sum(1 for t in fp_common if bool(pt2[t].get("success")))
        verdict["paired"]["full_pool_record_only"] = {
            "n_tasks": len(fp_common),
            "a0_success_rate": f_s0 / len(fp_common),
            "a2_success_rate": f_s2 / len(fp_common),
            "delta_pp": (f_s2 - f_s0) / len(fp_common) * 100,
            "note": "secondary read only — §6.1 gate is the frozen 96-task panel subset",
        }
        print(f"  record-only full pool: n={len(fp_common)} "
              f"A0={f_s0 / len(fp_common):.4f} A2={f_s2 / len(fp_common):.4f} "
              f"delta={(f_s2 - f_s0) / len(fp_common) * 100:+.2f}pp")

    # training identity + aux machinery evidence (hkoeq attempt-3 artifacts,
    # produced BEFORE the kill — rescue reuses them untouched)
    try:
        t0 = load_train(a0_train_cid)
        t2 = load_train(a2_train_cid)
    except Exception as e:  # noqa: BLE001
        print("FATAL: train_result missing:", repr(e))
        verdict["fatal"] = f"train_result missing: {e!r}"
        return verdict, 1
    ok &= check("A0 train ok", t0.get("ok") is True)
    ok &= check("A2 train ok", t2.get("ok") is True)
    ok &= check(f"A0/A2 batches consumed ({a0_batches}/{expected_batches})",
                int(t0.get("rollout_batches_done") or 0) == a0_batches
                and int(t2.get("rollout_batches_done") or 0) == expected_batches,
                f"{t0.get('rollout_batches_done')}/{t2.get('rollout_batches_done')}")
    d0 = t0["export"]["adapter_digest"]
    d2 = t2["export"]["adapter_digest"]
    ok &= check("A2 adapter differs from A0", d2 != d0, f"{d0[:12]} vs {d2[:12]}")
    verdict["paired"]["init_adapters_match"] = (
        t0.get("lora", {}).get("init_adapter_digest") == t2.get("lora", {}).get("init_adapter_digest")
    )
    ok &= check("same init adapter digest (P1 §4)", verdict["paired"]["init_adapters_match"])
    mg = runs_root / a2_train_cid / "train" / "metrics_global.jsonl"
    metrics2 = [json.loads(l) for l in mg.read_text().splitlines() if l.strip()] if mg.exists() else []
    db = [float(m.get("rl_metrics", {}).get("d_bank_abs_mean", 0)) for m in metrics2]
    ok &= check("A2 bank signal present (d_bank>0 somewhere)", any(v > 0 for v in db), db)

    verdict["ok"] = bool(ok)
    # panel digest read from the manifest itself (no hardcoding across panels)
    try:
        _md = json.loads(Path(manifest_path).read_text())
        _digest = str(_md.get("manifests", {}).get("alfworld", {}).get("digest", ""))[:8]
    except Exception:  # noqa: BLE001
        _digest = ""
    verdict["provenance"] = {
        "verifier": "scripts/verify_e2_screen_20261128.py",
        "mode": mode,
        "panel_manifest": {"path": str(manifest_path), "digest": _digest, "n_ids": expected_tasks},
        "campaign_ids": {"a0_eval": a0_cid, "a2_eval": a2_cid,
                         "a0_train": a0_train_cid, "a2_train": a2_train_cid},
        "manifest_authoritative_gap": (
            "eval configs carried suite.split_manifest but not "
            "suite.manifest_is_authoritative; both eval paths fell back to the "
            "full weight_dev pool (788 tasks). Gate applied to the pre-registered "
            "panel subset; full pool recorded as secondary."
        ),
        "rescue_note": rescue_note or (
            "hkoeq (E2-r3) trained both arms ok (10 batches each) but its panel "
            "eval ran SERIAL (entry missed RSI_PANEL_WORKERS); per user decision "
            "at the 15:30 checkpoint the job was stopped and the eval stage was "
            "resubmitted as parallel eval-only jobs reusing the trained adapters."
        ),
        "rescue_jobs": rescue_jobs or {},
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_artifacts_source": "hkoeq attempt 3 (untouched by rescue eval jobs)",
    }
    return verdict, (0 if verdict["ok"] else 1)


def write_out(verdict, out_path: Path):
    out_path.write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
    print("verdict written:", out_path, "| ok =", verdict["ok"])


def build_fixture(fixture_dir: Path, variant: str,
                  a0_cid=DEFAULT_A0_CID, a2_cid=DEFAULT_A2_CID,
                  a0_train_cid=DEFAULT_A0_TRAIN_CID, a2_train_cid=DEFAULT_A2_TRAIN_CID):
    """Synthetic runs tree for verifier self-validation (same method as the
    2026-11-27 E2 precheck fixtures). 96 tasks, 6 families x 16."""
    fams = [f"f{i}" for i in range(1, 7)]
    a0_fails = {"f1": 12, "f2": 10, "f3": 10, "f4": 10, "f5": 9, "f6": 9}  # 60 fails
    a2_fails_pos = {"f1": 9, "f2": 10, "f3": 11, "f4": 9, "f5": 9, "f6": 6}  # 54 fails
    a2_fails_neg = dict(a2_fails_pos, f2=12, f5=11)  # flip 4 a2 successes -> 58 fails (+2.08pp < 3pp)
    a2_fails = a2_fails_pos if variant == "pos" else a2_fails_neg

    def task_id(fam_name, k):
        # real per_task key shape: parts[3] = "{fam}-{k}" -> fam() = fam_name
        return f"alfworld:train/json_2.1.1/train/{fam_name}-{k}"

    per = {}
    for f in fams:
        for k in range(16):
            tid = task_id(f, k)
            t0_fail = k < a0_fails[f]
            t2_fail = k < a2_fails[f]
            # truncation: exactly 4 per arm, on a0-successful tasks (identical sets,
            # so the truncation gate sees 0pp up in both variants)
            trunc0 = (not t0_fail) and k in (12, 13, 14, 15)
            trunc2 = (not t2_fail) and k in (12, 13, 14, 15)
            per[("a0", tid)] = {"success": not t0_fail,
                                "terminated_reason": "max_actions" if trunc0 else "stop"}
            per[("a2", tid)] = {"success": not t2_fail,
                                "terminated_reason": "max_actions" if trunc2 else "stop"}
    # 20 non-panel tasks per arm (identical stats both arms) — simulates the
    # full-pool fallback (788 > 96); they must NOT affect the panel-subset gate.
    panel_ids = [task_id(f, k) for f in fams for k in range(16)]
    for j in range(20):
        tid = f"alfworld:train/json_2.1.1/train/extra-{j}"
        per[("a0", tid)] = {"success": j < 10, "terminated_reason": "stop"}
        per[("a2", tid)] = {"success": j < 10, "terminated_reason": "stop"}

    fixture_dir.mkdir(parents=True, exist_ok=True)
    for arm, dig, ev_cid, tr_cid in (
            ("a0", "66d0fc86fixture", a0_cid, a0_train_cid),
            ("a2", "11350e6bfixture", a2_cid, a2_train_cid)):
        ev = {"ok": True,
              "result": {"per_task": {t: v for (a, t), v in per.items() if a == arm},
                         "suite": {"synthetic": False}}}
        d = fixture_dir / ev_cid / "eval"
        d.mkdir(parents=True, exist_ok=True)
        (d / "eval_0001.json").write_text(json.dumps(ev), encoding="utf-8")
        tr = {"ok": True, "rollout_batches_done": 10,
              "export": {"adapter_digest": dig},
              "lora": {"init_adapter_digest": "e4ae23f5fixture"}}
        d = fixture_dir / tr_cid / "train"
        d.mkdir(parents=True, exist_ok=True)
        (d / "train_result.json").write_text(json.dumps(tr), encoding="utf-8")
    mg = fixture_dir / a2_train_cid / "train" / "metrics_global.jsonl"
    mg.write_text("\n".join(json.dumps({"rl_metrics": {"d_bank_abs_mean": 0.025 + 0.001 * i}})
                            for i in range(8)) + "\n", encoding="utf-8")
    # frozen panel manifest with the same schema as the real one (role entry)
    man = {"schema_version": "rsi_split_v1", "campaign_id": "fixture",
           "provenance": {"note": "fixture"},
           "manifests": {"alfworld": {
               "manifest_id": "fixture:alfworld", "domain": "alfworld",
               "assignments": [{"role": "weight_dev", "round_index": None,
                                "task_ids": panel_ids}],
               "groups": {}, "digest": "fixturedigest"}}}
    fman = fixture_dir / "panel_manifest.json"
    fman.write_text(json.dumps(man), encoding="utf-8")
    # expectations computed from the construction (exact fractions, no rounding)
    a0_success = 96 - sum(a0_fails.values())
    a2_success = 96 - sum(a2_fails.values())
    delta_pp = (a2_success - a0_success) / 96 * 100
    if variant == "pos":
        # a0 36/96=37.5%, a2 42/96=43.75% -> +6.25pp; families f1 12->9, f6 9->6
        exp = {"delta_pp": delta_pp, "expect_ok": True, "expect_fails": 0}
    else:
        # a2 38/96=39.58% -> +2.083pp < 3pp -> only the 3pp gate rejects
        exp = {"delta_pp": delta_pp, "expect_ok": False, "expect_fails": 1}
    (fixture_dir / "fixture_expectation.json").write_text(json.dumps(exp), encoding="utf-8")
    return exp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-root", default="/mnt/songzijun/Capability_Evolution/RSI/runs")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST,
                    help="frozen panel manifest (96 pre-registered ids)")
    ap.add_argument("--out", default=None, help="verdict path (default <runs-root>/e2_screen_verdict.json)")
    ap.add_argument("--jobs", default="", help="rescue queue job ids, e.g. a0=t-xxx,a2=t-yyy (provenance)")
    ap.add_argument("--fixture", choices=["pos", "neg"], default=None)
    ap.add_argument("--fixture-dir", default="/tmp/rsi_e2_verifier_fixture")
    ap.add_argument("--a0-cid", default=DEFAULT_A0_CID, help="A0 eval campaign dir name under runs-root")
    ap.add_argument("--a2-cid", default=DEFAULT_A2_CID, help="A2 eval campaign dir name under runs-root")
    ap.add_argument("--a0-train-cid", default=DEFAULT_A0_TRAIN_CID)
    ap.add_argument("--a2-train-cid", default=DEFAULT_A2_TRAIN_CID)
    ap.add_argument("--expected-tasks", type=int, default=EXPECTED_TASKS)
    ap.add_argument("--expected-batches", type=int, default=EXPECTED_BATCHES)
    ap.add_argument("--a0-expected-batches", type=int, default=None,
                    help="override batches expectation for A0 only (smoke reuses the real 10-batch A0 artifacts)")
    ap.add_argument("--mode", default="rescue-eval-parallel", help="provenance mode string")
    ap.add_argument("--note", default="", help="provenance note override")
    args = ap.parse_args()

    a0_batches = args.a0_expected_batches if args.a0_expected_batches is not None else args.expected_batches

    if args.fixture:
        fdir = Path(args.fixture_dir)
        exp = build_fixture(fdir, args.fixture, a0_cid=args.a0_cid, a2_cid=args.a2_cid,
                            a0_train_cid=args.a0_train_cid, a2_train_cid=args.a2_train_cid)
        v, rc = build_verdict(fdir, manifest_path=str(fdir / "panel_manifest.json"),
                              rescue_jobs={}, rescue_note=f"fixture:{args.fixture}",
                              a0_cid=args.a0_cid, a2_cid=args.a2_cid,
                              a0_train_cid=args.a0_train_cid, a2_train_cid=args.a2_train_cid,
                              expected_tasks=args.expected_tasks,
                              expected_batches=a0_batches, mode=f"fixture:{args.fixture}")
        write_out(v, fdir / "e2_screen_verdict.json")
        failed = [c["name"] for c in v["checks"] if not c["ok"]]
        assert v["ok"] is exp["expect_ok"], (v["ok"], exp)
        assert len(failed) == exp["expect_fails"], (failed, exp)
        assert abs(v["paired"]["delta_pp"] - exp["delta_pp"]) < 1e-6, v["paired"]["delta_pp"]
        assert v["artifact_task_counts"]["a0"] == 116 and v["artifact_task_counts"]["a2"] == 116
        assert v["paired"]["full_pool_record_only"]["n_tasks"] == 116
        print(f"FIXTURE {args.fixture}: expectation met (ok={v['ok']}, failed={failed})")
        sys.exit(0 if args.fixture == "pos" else 0)

    runs_root = Path(args.runs_root)
    jobs = dict(kv.split("=", 1) for kv in args.jobs.split(",") if kv.strip())
    v, rc = build_verdict(runs_root, manifest_path=args.manifest, rescue_jobs=jobs,
                          rescue_note=args.note,
                          a0_cid=args.a0_cid, a2_cid=args.a2_cid,
                          a0_train_cid=args.a0_train_cid, a2_train_cid=args.a2_train_cid,
                          expected_tasks=args.expected_tasks,
                          expected_batches=args.expected_batches,
                          a0_batches=args.a0_expected_batches, mode=args.mode)
    write_out(v, Path(args.out) if args.out else runs_root / "e2_screen_verdict.json")
    sys.exit(rc)


if __name__ == "__main__":
    main()
