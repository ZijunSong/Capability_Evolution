#!/usr/bin/env python3
"""ALFWorld round-B1-D ADAPTER acceptance eval (plan v2 §7.1 chain, 2026-12-07).

Fork of the PROVEN three-arm driver scripts/run_round_b1_adapteval.py
(§7.1 formal r1 + attempt-2 replication both ran this code; salvage-validated
schema tolerance preserved verbatim) with the B1-D arm's facts:

  * arm    D = runs/round_b1d_alfworld9b_20261207_r1/train/export
           (legacy-HarnessOPD paired_differential 42-step epoch, parent 63eea503)
  * cells  D_R : arm D adapter + residual bank R  ("new_min", deployment face)
           D_E : arm D adapter + full bank E_1  ("new_full", runtime q added back)
  * baselines (formal, all identity re-gated, ZERO re-burn per §7.2):
      (M_parent,E) old_full — 9B probe formal artifact, arm "E"  (bank a8107d83)
      (M_parent,R) old_min  — 9B probe formal artifact, arm "R"  (bank 60495c0c)
      A_R          — §7.1 adapteval formal episode rows, cell "A_R"
                     (arm A outcome-only adapter + residual; eval worker
                     3d370922 offline-locked in the §7.1 chain)

Pre-registered B1-D four-gate matrix (frozen in
docs/alfworld_roundB1D_harnessopd_1ep_20261207.md §四 BEFORE the D training
launched; paired by (task, seed), bootstrap 10k fixed-seed 20261206, 95%):

  ① recipe total value    D_R − (M_parent,R)  >= 0        (gate: non-negative)
  ② teacher parity        D_R − (M_parent,E)  direction readout (>=0 = the
                          +15.1pp gap eaten into weights)
  ③ runtime replaceability  D_E − D_R upper bound < +2.0 pp = q internalized
  ④ vs outcome-only       D_R − A_R           direction (legacy signal vs
                          pure outcome on the same epoch)

Seed-7 supplement note: the pre-training baselines now also have a third
seed (s7 formal, n3_summary) — the four gates REMAIN on the frozen 2-seed
protocol (seeds 42/123); s7 is a supplement, not a gate re-registration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

RSI_ROOT = Path("/mnt/songzijun/Capability_Evolution/RSI")

BANKS = {
    "residual": RSI_ROOT / "banks/round_20261202/round_b1_residual",
    "full": RSI_ROOT / "banks/round_20261202/round_b1_full",
}
# Identity freeze (probe formal r1 verified digests).
BANK_DIGEST_PREFIX = {"residual": "60495c0c", "full": "a8107d83"}

ARMS = {
    "D": RSI_ROOT / "runs/round_b1d_alfworld9b_20261207_r1/train/export",
}
M_PARENT_POLICY_PREFIX = "63eea503"  # 9B round-start M_0 (probe formal verified)

CELLS = {
    "D_R": {"bank": "residual", "arm": "D"},
    "D_E": {"bank": "full", "arm": "D"},
}

PANELS_JSON = RSI_ROOT / "runs/round_20261202/panels/round_20261202_panels.json"
BASELINE_ROWS_DEFAULT = RSI_ROOT / "runs/round_b1_probe_alfworld9b_20261205/probe/episode_probe.jsonl"
AR_ROWS_DEFAULT = RSI_ROOT / "runs/round_b1_adapteval_alfworld9b_formal_r1/episode_adapteval.jsonl"
# Offline-locked in the §7.1 chain (entry tripwire WORKER_A): A arm's eval
# worker policy digest prefix = sha256(base 63eea503…|adig 4b68d50f…).
A_WORKER_PREFIX = "3d370922"
BASELINE_ARM_E = "E"  # 9B probe artifact label for the full-harness arm
BASELINE_ARM_R = "R"  # 9B probe artifact label for the residual-harness arm

BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261206  # pre-registered fixed RNG for intervals


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finish_block_reasons(steps: list) -> list:
    reasons = []
    for st in steps or []:
        if st.get("kind") != "error":
            continue
        head = str(st.get("obs_head") or "")
        if head.startswith("finish blocked:"):
            reasons.append(head.split("finish blocked:", 1)[1].strip())
    return reasons


def per_task_rows(cell: str, seed: int, res: dict) -> list:
    rows = []
    inner = res["result"]
    for tid, tv in inner["per_task"].items():
        det = tv.get("details", {}) or {}
        rows.append({
            "task_id": tid,
            "seed": seed,
            "cell": cell,
            "bank_digest": res.get("bank_digest"),
            "policy_digest": tv.get("policy_digest") or res.get("policy_digest"),
            "value": tv.get("value"),
            "won": det.get("won"),
            "final_reward": det.get("final_reward"),
            "n_commands": det.get("n_commands"),
            "n_decisions": tv.get("n_decisions"),
            "component_errors": tv.get("component_errors") or {},
            "finish_block_reasons": finish_block_reasons(tv.get("steps")),
            "n_steps": len(tv.get("steps") or []),
        })
    return rows


def load_arm_identity(arm: str, export_dir: Path, mpp: str) -> dict:
    art = json.load(open(export_dir / "policy_artifact.json"))
    inner = art.get("artifact", art)
    pid = str(inner.get("policy_id") or "")
    parent = str(inner.get("parent_policy_id") or "")
    adig = str(inner.get("adapter_digest") or art.get("adapter_digest") or "")
    assert len(pid) == 64, f"arm {arm}: policy_id not 64-hex: {pid!r}"
    assert parent.startswith(mpp), \
        f"arm {arm}: parent {parent[:8]} is not M_0 ({mpp}) — wrong export"
    assert (export_dir / "adapter.pt").is_file(), f"arm {arm}: adapter.pt missing"
    return {"policy_id": pid, "adapter_digest": adig, "dir": str(export_dir)}


def eval_worker_policy_id(cfg, export_dir: Path, mpp: str) -> tuple[str, str]:
    """Eval-side worker identity = sha256(base_policy_id + "|" + adapter_digest).

    The eval worker refreshes its artifact in ``_maybe_load_trained_adapter``
    with THIS composition (providers/factory.py); the export-time
    ``PolicyArtifact.make(kind="trained")`` policy_id is a DIFFERENT hash face
    and must NOT be passed as expected_policy_digest (smoke qz5tb lesson,
    迭代 11: ProtocolViolation after a full A_R cell had already run).
    Cross-checks the reloaded adapter content digest against the export
    artifact, so the whole chain export→reload→identity is verified offline
    BEFORE any pod time is spent.
    """
    import torch

    from rsi.providers.factory import policy_identity_digest
    from rsi.training.lora import adapter_digest

    base_id = str(policy_identity_digest(cfg))
    assert base_id.startswith(mpp), \
        f"cfg base policy {base_id[:8]} is not M_0 ({mpp})"
    state = torch.load(export_dir / "adapter.pt", map_location="cpu", weights_only=False)
    adig = str(adapter_digest(state))
    worker_id = hashlib.sha256(f"{base_id}|{adig}".encode()).hexdigest()
    return worker_id, adig


def load_baseline_rows_bank(path: Path, panel_ids: list, seeds: list, mpp: str,
                            arm_label: str, bank_prefix: str, cell_label: str) -> dict:
    """Probe formal reuse, generalized over the bank face.

    (M_parent,E) = probe full-harness arm rows  (arm "E", bank a8107d83)
    (M_parent,R) = probe residual-harness arm rows (arm "R", bank 60495c0c)
    — both byte-identical to the probe formal's identity (M_0 + that bank)."""
    want = set(panel_ids)
    rows: dict[int, list] = {s: [] for s in seeds}
    n_seen = 0
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("arm") != arm_label or int(r.get("seed")) not in rows:
                continue
            n_seen += 1
            problems = []
            pd = str(r.get("policy_digest") or "")
            if pd and not pd.startswith(mpp):
                problems.append(f"policy {pd[:8]} != {mpp}")
            bd = str(r.get("bank_digest") or "")
            if bd and not bd.startswith(bank_prefix):
                problems.append(f"bank {bd[:8]} != {bank_prefix}")
            if r.get("component_errors"):
                problems.append(f"component_errors {r['component_errors']}")
            if r["task_id"] not in want:
                problems.append("task not on panel")
            if problems:
                print(f"FATAL: baseline row identity ({cell_label}): "
                      f"{r['task_id']} s{r['seed']}: {problems}", file=sys.stderr)
                raise SystemExit(2)
            row = dict(r)
            row["cell"] = cell_label
            rows[int(r["seed"])].append(row)
    for s in seeds:
        got = {r["task_id"] for r in rows[s]}
        if got != want:
            print(f"FATAL: baseline ({cell_label}) seed {s} coverage "
                  f"{len(got)}/{len(want)} missing={sorted(want - got)[:4]}",
                  file=sys.stderr)
            raise SystemExit(2)
    print(f"[adapteval] baseline ({cell_label}) reused: {n_seen} rows "
          f"(probe formal arm {arm_label}, bank {bank_prefix}, identity re-gated)",
          flush=True)
    return rows


def load_ar_rows(path: Path, panel_ids: list, seeds: list) -> dict:
    """A_R reuse from the §7.1 adapteval formal artifact (arm A = outcome-only
    adapter + residual bank; eval worker 3d370922 offline-locked there).

    Rows were written by the SAME per_task_rows schema (full §7.1 formal), so
    identity gates re-check policy prefix / bank prefix / component_errors /
    panel coverage per seed — no schema surprises on the xr5z1 family."""
    want = set(panel_ids)
    rows: dict[int, list] = {s: [] for s in seeds}
    n_seen = 0
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("cell") != "A_R" or int(r.get("seed")) not in rows:
                continue
            n_seen += 1
            problems = []
            pd = str(r.get("policy_digest") or "")
            if pd and not pd.startswith(A_WORKER_PREFIX):
                problems.append(f"policy {pd[:8]} != A worker {A_WORKER_PREFIX}")
            bd = str(r.get("bank_digest") or "")
            if bd and not bd.startswith(BANK_DIGEST_PREFIX["residual"]):
                problems.append(f"bank {bd[:8]} != {BANK_DIGEST_PREFIX['residual']}")
            if r.get("component_errors"):
                problems.append(f"component_errors {r['component_errors']}")
            if r["task_id"] not in want:
                problems.append("task not on panel")
            if problems:
                print(f"FATAL: A_R reuse row identity: {r['task_id']} s{r['seed']}: "
                      f"{problems}", file=sys.stderr)
                raise SystemExit(2)
            rows[int(r["seed"])].append(r)
    for s in seeds:
        got = {r["task_id"] for r in rows[s]}
        if got != want:
            print(f"FATAL: A_R reuse seed {s} coverage {len(got)}/{len(want)} "
                  f"missing={sorted(want - got)[:4]}", file=sys.stderr)
            raise SystemExit(2)
    print(f"[adapteval] baseline (A_R) reused: {n_seen} rows "
          f"(§7.1 adapteval formal, worker {A_WORKER_PREFIX}, identity re-gated)",
          flush=True)
    return rows


def block_hist(rows: list) -> dict:
    hist: dict[str, int] = {}
    for r in rows:
        # baseline rows (probe artifact reuse) lack this field (xr5z1
        # salvage: same schema-gap family as n_commands)
        for reason in (r.get("finish_block_reasons") or []):
            hist[reason[:120]] = hist.get(reason[:120], 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: -kv[1]))


def paired_delta(base_rows: list, treat_rows: list) -> dict:
    """Paired delta treatment − baseline over shared task ids."""
    b = {r["task_id"]: r for r in base_rows}
    t = {r["task_id"]: r for r in treat_rows}
    shared = sorted(set(b) & set(t))
    per_task, b2g, g2b, ties = [], [], [], 0
    for tid in shared:
        d = (t[tid]["value"] or 0.0) - (b[tid]["value"] or 0.0)
        # baseline rows (probe artifact reuse) may lack n_commands (formal
        # xr5z1 attempt-0 died here: KeyError 'n_commands' AFTER all 8 cells
        # had run) — .get, and the cmd_delta against a baseline without the
        # field degrades to 0 rather than killing a completed formal.
        per_task.append({"task_id": tid, "delta": d,
                         "cmd_delta": (t[tid].get("n_commands") or 0)
                                      - (b[tid].get("n_commands") or 0)})
        if d > 0:
            b2g.append(tid)
        elif d < 0:
            g2b.append(tid)
        else:
            ties += 1
    return {"per_task": per_task, "n_paired": len(shared),
            "n_bad_to_good": len(b2g), "n_good_to_bad": len(g2b), "n_tie": ties}


def bootstrap_ci(per_task: list, n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict:
    vals = [d["delta"] for d in per_task]
    if not vals:
        return {"lo_pp": None, "hi_pp": None}
    rng = random.Random(seed)
    m = len(vals)
    means = []
    for _ in range(n):
        means.append(statistics.fmean(vals[rng.randrange(m)] for _ in range(m)))
    means.sort()
    lo = means[int(0.025 * (n - 1))]
    hi = means[int(0.975 * (n - 1))]
    return {"lo_pp": round(100.0 * lo, 3), "hi_pp": round(100.0 * hi, 3)}


def comparison(base_key: str, treat_key: str, rows_by_key: dict, seeds: list) -> dict:
    per_seed = []
    for s in seeds:
        pr = paired_delta(rows_by_key[(base_key, s)], rows_by_key[(treat_key, s)])
        vals = [d["delta"] for d in pr["per_task"]]
        per_seed.append({
            "seed": s, **{k: pr[k] for k in ("n_paired", "n_bad_to_good", "n_good_to_bad", "n_tie")},
            "mean_delta_pp": round(100.0 * statistics.fmean(vals), 3) if vals else None,
            "bootstrap": bootstrap_ci(pr["per_task"], seed=BOOTSTRAP_SEED + s),
            "per_task": pr["per_task"],
        })
    pooled_pt = [d for s in per_seed for d in s["per_task"]]
    vals = [d["delta"] for d in pooled_pt]
    return {
        "baseline": base_key, "treatment": treat_key,
        "per_seed": per_seed,
        "pooled": {
            "n_pairs": len(pooled_pt),
            "mean_delta_pp": round(100.0 * statistics.fmean(vals), 3) if vals else None,
            "n_bad_to_good": sum(s["n_bad_to_good"] for s in per_seed),
            "n_good_to_bad": sum(s["n_good_to_bad"] for s in per_seed),
            "bootstrap": bootstrap_ci(pooled_pt, seed=BOOTSTRAP_SEED),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=("smoke", "formal"), required=True)
    ap.add_argument("--panel", default=None)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--cells", nargs="+", choices=sorted(CELLS), default=None)
    ap.add_argument("--baseline-rows", default=str(BASELINE_ROWS_DEFAULT))
    ap.add_argument("--baseline-rows-ar", default=str(AR_ROWS_DEFAULT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm-dir", action="append", default=None, metavar="ARM=DIR",
                    help="override the D arm export dir, e.g. --arm-dir D=/path/export")
    ap.add_argument("--m-parent-prefix", default=M_PARENT_POLICY_PREFIX,
                    help="parent-policy digest prefix for M_0 identity gates "
                         "(default = 9B round start 63eea503)")
    args = ap.parse_args()

    mode = args.mode
    panel = args.panel or ("probe_dev" if mode == "smoke" else "decision_dev")
    seeds = args.seeds or ([42] if mode == "smoke" else [42, 123])
    cells = args.cells or sorted(CELLS)
    cap = args.max_tasks or 0
    mpp = str(args.m_parent_prefix)

    arms = dict(ARMS)
    for spec in (args.arm_dir or []):
        k, _, v = spec.partition("=")
        k = k.strip().upper()
        if k not in {"D"} or not v:
            print(f"FATAL: --arm-dir expects D=<dir>, got {spec!r}", file=sys.stderr)
            return 2
        arms[k] = Path(v)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from rsi.config import load_config
    from rsi.evaluation.service import run_eval

    cfg = load_config(str(args.config))

    panels = json.load(open(PANELS_JSON))
    panel_ids = list(panels["panels"][panel]["task_ids"])
    if cap:
        panel_ids = panel_ids[:cap]
    want = set(panel_ids)

    # ---- identity sources (fail-loud BEFORE any eval) ------------------------
    arms_needed = sorted({CELLS[c]["arm"] for c in cells})
    ident = {a: load_arm_identity(a, arms[a], mpp) for a in arms_needed}
    # Eval-side worker identity (the hash face run_eval actually gates on).
    # Computed here — before a single episode — from the SAME factory formula
    # the workers use, so a composition drift fails in seconds, not after a
    # 2h cell (smoke qz5tb burned a full A_R cell behind the old bug).
    for a in arms_needed:
        wid, adig = eval_worker_policy_id(cfg, arms[a], mpp)
        assert adig == ident[a]["adapter_digest"], \
            f"arm {a}: reload digest {adig[:8]} != export digest " \
            f"{ident[a]['adapter_digest'][:8]} — export/reload chain broken"
        assert len(wid) == 64 and wid != ident[a]["policy_id"], \
            f"arm {a}: eval worker identity malformed: {wid!r}"
        ident[a]["eval_policy_id"] = wid
    print("[adapteval] eval worker identities: " + " ".join(
        f"{a}=…{ident[a]['eval_policy_id'][:8]}" for a in arms_needed), flush=True)

    bank_ids = {}
    for bk in sorted({CELLS[c]["bank"] for c in cells}):
        from rsi.evaluation.service import resolve_bank
        dig = str(resolve_bank("bank", str(BANKS[bk])).bank_digest)
        assert dig.startswith(BANK_DIGEST_PREFIX[bk]), \
            f"bank {bk}: digest {dig[:8]} != frozen {BANK_DIGEST_PREFIX[bk]}"
        bank_ids[bk] = dig

    # ---- freshness pre-flight (§7.5 assert_fresh_eval_dir made fail-fast) ----
    # The service's exclusive-create check fires at the WRITE step — after a
    # full cell has already run.  A stale namespace from a previous attempt
    # must abort BEFORE any episode (onp8e retry burned 2h behind this; 85nf1
    # burned its own pre-flight first — this block must sit AFTER bank_ids).
    from pathlib import Path as _P
    _runs_root = cfg.resolve_path(str(cfg.section("execution").get("runs_root", "runs")))
    _eval_dir = _P(str(_runs_root)) / cfg.campaign_id / "eval"
    _stale = []
    for _s in seeds:
        for _c in cells:
            _sp = CELLS[_c]
            _tag = (f"{panel}_bank_{bank_ids[_sp['bank']][:8]}_{_s}"
                    f"_{ident[_sp['arm']]['eval_policy_id'][:16]}")
            if (_eval_dir / f"eval_{_tag}.json").exists():
                _stale.append(str(_eval_dir / f"eval_{_tag}.json"))
    if _stale:
        print("FATAL: stale eval outputs from a previous attempt — assert_fresh_eval_dir "
              "would fire after the cells ran.  Archive the namespace first:",
              *_stale, sep="\n  ", file=sys.stderr)
        return 2

    baseline_E = baseline_R = baseline_AR = None
    if mode == "formal":
        # §7.2 reuse covers decision_dev only — smoke (probe_dev) validates
        # wiring via D_E − D_R alone.
        baseline_E = load_baseline_rows_bank(Path(args.baseline_rows), panel_ids, seeds,
                                             mpp, BASELINE_ARM_E,
                                             BANK_DIGEST_PREFIX["full"], "M_parent_E")
        baseline_R = load_baseline_rows_bank(Path(args.baseline_rows), panel_ids, seeds,
                                             mpp, BASELINE_ARM_R,
                                             BANK_DIGEST_PREFIX["residual"], "M_parent_R")
        baseline_AR = load_ar_rows(Path(args.baseline_rows_ar), panel_ids, seeds)

    print(f"[adapteval] mode={mode} panel={panel} tasks={len(panel_ids)} "
          f"seeds={seeds} cells={cells}", flush=True)
    print(f"[adapteval] arms: " + " ".join(
        f"{a}=…{ident[a]['policy_id'][:8]}(adig {ident[a]['adapter_digest'][:8]})"
        for a in arms_needed), flush=True)

    rows_by_key: dict = {}
    for seed in seeds:
        for cell in cells:
            spec = CELLS[cell]
            bank = BANKS[spec["bank"]]
            ad = ident[spec["arm"]]
            if spec["arm"]:
                os.environ["RSI_POLICY_ADAPTER"] = ad["dir"]
            else:  # not reachable today; guard for a future base cell
                os.environ.pop("RSI_POLICY_ADAPTER", None)
            t0 = time.time()
            res = run_eval(
                cfg,
                harness="bank",
                bank_ref=str(bank),
                split=panel,
                seed=seed,
                max_per_domain=(cap or None),
                expected_policy_digest=ad["eval_policy_id"],
                expected_bank_digest=bank_ids[spec["bank"]],
                expected_task_ids=want,
                write=True,
            )
            os.environ.pop("RSI_POLICY_ADAPTER", None)
            if not res.get("ok"):
                print(f"FATAL: eval cell={cell} seed={seed} not ok: "
                      f"{json.dumps(res, default=str)[:800]}", file=sys.stderr)
                return 2
            rows = per_task_rows(cell, seed, res)
            rows_by_key[(cell, seed)] = rows
            if baseline_E is not None:
                rows_by_key[("M_parent_E", seed)] = baseline_E[seed]
                rows_by_key[("M_parent_R", seed)] = baseline_R[seed]
                rows_by_key[("A_R", seed)] = baseline_AR[seed]
            c = res["result"]["costs"]
            print(f"[adapteval] cell={cell} seed={seed} n={c['n_tasks']} "
                  f"success={c['task_success']} "
                  f"macro={res['result']['suite']['macro_score']:.4f} "
                  f"extra_llm={c['extra_llm_calls']} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    # ---- identity gates ------------------------------------------------------
    problems = []
    for (cell, seed), rows in rows_by_key.items():
        got = {r["task_id"] for r in rows}
        if got != want:
            problems.append(f"coverage cell={cell} seed={seed}: "
                            f"missing={sorted(want - got)[:4]}")
        if cell in ("M_parent_E", "M_parent_R"):
            expect_prefix = mpp
        elif cell == "A_R":
            expect_prefix = A_WORKER_PREFIX
        else:
            expect_prefix = ident[CELLS[cell]["arm"]]["eval_policy_id"][:8]
        for r in rows:
            if r["component_errors"]:
                problems.append(f"component_errors cell={cell} seed={seed} "
                                f"task={r['task_id']}")
            pd = str(r["policy_digest"] or "")
            if pd and not pd.startswith(expect_prefix):
                problems.append(f"policy identity cell={cell} seed={seed} "
                                f"task={r['task_id']}: {pd[:8]} != {expect_prefix}")
    if problems:
        print("FATAL: identity gates failed:", *problems, sep="\n  ", file=sys.stderr)
        (out / "adapteval_report.json").write_text(json.dumps(
            {"ok": False, "problems": problems, "mode": mode}, indent=1))
        return 2

    # ---- artifacts -----------------------------------------------------------
    ep_fp = out / "episode_adapteval.jsonl"
    with open(ep_fp, "w") as f:
        for (cell, seed) in sorted(rows_by_key, key=lambda k: (k[1], k[0])):
            for r in rows_by_key[(cell, seed)]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- pre-registered B1-D four-gate matrix --------------------------------
    matrix = {}
    if "D_R" in cells:
        if baseline_R is not None:
            # ① recipe total value: D_R − old_min >= 0
            matrix["gate1_recipe_total_value_D_R_minus_old_min"] = comparison(
                "M_parent_R", "D_R", rows_by_key, seeds)
            # ② teacher parity direction: D_R − old_full (>=0 = gap eaten into weights)
            matrix["gate2_teacher_parity_direction_D_R_minus_old_full"] = comparison(
                "M_parent_E", "D_R", rows_by_key, seeds)
        else:
            matrix["gate1_recipe_total_value_D_R_minus_old_min"] = {
                "skipped": "probe baselines only loaded in formal mode (decision_dev)"}
            matrix["gate2_teacher_parity_direction_D_R_minus_old_full"] = {
                "skipped": "probe baselines only loaded in formal mode (decision_dev)"}
        if "D_E" in cells:
            # ③ runtime replaceability: D_E − D_R upper bound < +2.0 pp
            matrix["gate3_runtime_replaceability_D_E_minus_D_R"] = comparison(
                "D_R", "D_E", rows_by_key, seeds)
        if baseline_AR is not None:
            # ④ vs outcome-only: D_R − A_R (legacy signal vs pure outcome)
            matrix["gate4_vs_outcome_only_D_R_minus_A_R"] = comparison(
                "A_R", "D_R", rows_by_key, seeds)
        else:
            matrix["gate4_vs_outcome_only_D_R_minus_A_R"] = {
                "skipped": "A_R reuse only loaded in formal mode (decision_dev)"}

    eval_table = []
    for seed in seeds:
        for cell in sorted(set(c for (c, _) in rows_by_key)):
            rows = rows_by_key[(cell, seed)]
            eval_table.append({
                "cell": cell, "seed": seed, "n": len(rows),
                "success": sum(1 for r in rows if (r["value"] or 0) > 0),
                "success_rate_pp": round(100.0 * sum(1 for r in rows if (r["value"] or 0) > 0)
                                         / max(len(rows), 1), 2),
            })

    overhead = {}
    for cell in sorted({c for (c, _) in rows_by_key}):
        rws = [r for (cc, _), rs in rows_by_key.items() if cc == cell for r in rs]
        cmds = [r.get("n_commands") or 0 for r in rws]
        overhead[cell] = {
            "n_episodes": len(rws),
            "n_commands_mean": round(statistics.fmean(cmds), 2) if cmds else None,
            "n_commands_median": statistics.median(cmds) if cmds else None,
            "finish_block_reason_hist": block_hist(rws),
        }

    fingerprints = {
        "panels_json_sha256": sha256_file(PANELS_JSON),
        "panels_digest": panels.get("digest"),
        "panel_role": panel,
        "seeds": seeds,
        "cells": cells,
        "m_parent_prefix": mpp,
        "arms": {a: {"policy_id": ident[a]["policy_id"],
                     "eval_policy_id": ident[a]["eval_policy_id"],
                     "adapter_digest": ident[a]["adapter_digest"],
                     "adapter_sha256": sha256_file(arms[a] / "adapter.pt"),
                     "export_dir": ident[a]["dir"]} for a in arms_needed},
        "banks": {bk: {"path": str(BANKS[bk]), "digest": bank_ids[bk],
                       "manifest_sha256": sha256_file(BANKS[bk] / "manifest.json")}
                  for bk in bank_ids},
        "baseline_rows_E": (str(Path(args.baseline_rows)) if baseline_E is not None else None),
        "baseline_rows_R": (str(Path(args.baseline_rows)) if baseline_R is not None else None),
        "baseline_rows_AR": (str(Path(args.baseline_rows_ar)) if baseline_AR is not None else None),
        "a_worker_prefix": A_WORKER_PREFIX,
        "cfg_path": str(args.config),
        "mode": mode,
        "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED},
    }

    report = {
        "ok": True,
        "mode": mode,
        "panel": panel,
        "seeds": seeds,
        "cells": cells,
        "pre_registration": {
            "source": "docs/alfworld_roundB1D_harnessopd_1ep_20261207.md §四 "
                      "(frozen BEFORE the D training launched)",
            "main_metric": "official task_success, paired by (task, seed)",
            "gates": {
                "1_recipe_total_value": "D_R − (M_parent,R) >= 0 (non-negative)",
                "2_teacher_parity": "D_R − (M_parent,E) direction readout "
                                    "(>=0 = +15.1pp gap eaten into weights)",
                "3_runtime_replaceability": "D_E − D_R upper bound < +2.0 pp "
                                            "(runtime q internalized)",
                "4_vs_outcome_only": "D_R − A_R direction (legacy signal vs pure outcome)",
            },
            "seed_note": ("four gates REMAIN on the frozen 2-seed protocol "
                          "(seeds 42/123); the s7 supplement is a measurement "
                          "addition, not a gate re-registration"),
        },
        "eval_table": eval_table,
        "matrix": matrix,
        "overhead": overhead,
        "metering_notes": [
            "aux-YES (allowed) gate calls emit no event: visible block reasons "
            "are a LOWER bound of aux usage",
            "extra_llm_calls meters trace-event LLM calls, NOT component "
            "call_model — recorded, not the verifier readout",
        ],
        "fingerprints": fingerprints,
        "artifacts": {"episode_rows": str(ep_fp),
                      "report": str(out / "adapteval_report.json")},
    }
    (out / "adapteval_report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False))

    brief = {k: ({"pooled": v["pooled"]} if "pooled" in v
                 else {"skipped": v.get("skipped", True)})
             for k, v in matrix.items()}
    print(json.dumps({"ok": True, "matrix_brief": brief,
                      "report": str(out / "adapteval_report.json")}, indent=2),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
