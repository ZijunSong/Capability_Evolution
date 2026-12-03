#!/bin/bash
# 27B prerequisite audit r2 — CLEAN-CODE re-run (2026-11-27).
# Why r2 exists: the formal job t-20261127125014-o2cox launched its veto audit
# arm at 13:31:31, BEFORE the F11 audit fix landed on JuiceFS (teacher_audit.py
# 15:06, decision_scoring.py 15:30). That arm therefore scored with the OLD
# boundary (schema teacher_signal_audit_v1 — the "audit cut history one event
# late" bug), producing delta 0.2730 that plan §6.3 cannot accept as the gate.
# The guid arm (launched 16:12:26) already runs the FIXED v2 paired audit.
# r2 re-runs BOTH arms with the smoke-green v2 code into a NEW directory
# (never overwriting r1 products), one PROCESS per bank on its own GPU
# (parallel: veto cuda:0, guid cuda:1), and stamps every product with
# §6.3 fingerprints: schema=scoring_version=boundary_version + bank digest +
# policy_id + code snapshot sha256. Skip-on-retry REQUIRES the v2 stamps —
# the r1 skip logic (n_tasks + n_scored only) is exactly the trap §6.3
# warns about; r2 fixes it.
# Arms per plan §6.3 step 2 (64 stratified tasks × seed 17):
#   veto = original champion bank (runs/e1_alfworld_27b_r5/evolve/champion.json)
#   guid = converted pre-decision bank (banks/alfworld_bank_adv_v1_27b)
#   empty-bank control computed inside each arm (max_control_decisions=24).
# SMOKE: RSI_SMOKE=1 -> 8 tasks, *_smoke output dirs. Smoke MUST be green
# before the 64-task formal (v2 audit path has no pytest coverage; the o2cox
# guid arm is its first-ever end-to-end run).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
RUNTIME_CFG=$RSI_ROOT/configs/runtime_alfworld_confirm_27b_r1.yaml
CHAMPION=$RSI_ROOT/runs/e1_alfworld_27b_r5/evolve/champion.json
CONVERTED=$RSI_ROOT/banks/alfworld_bank_adv_v1_27b

SMOKE="${RSI_SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  AUDIT_TASKS=8
  OUT_ROOT="runs/teacher_audit_27b_20261127_r2codefix_smoke"
  CAMPAIGN_ID="alfworld_audit27b_r2codefix_smoke"
else
  AUDIT_TASKS=64
  OUT_ROOT="runs/teacher_audit_27b_20261127_r2codefix"
  CAMPAIGN_ID="alfworld_audit27b_r2codefix"
fi

export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"
mkdir -p "$OUT_ROOT"

echo "== STAGE 0/7: code snapshot (audit-path sha256, plan §6.3 fingerprint) =="
python3 - "$OUT_ROOT" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
root = Path("/mnt/songzijun/Capability_Evolution/RSI")
files = [
    "src/rsi/opd/teacher_audit.py", "src/rsi/opd/decision_scoring.py",
    "src/rsi/opd/records.py", "src/rsi/runtime/loop.py",
    "src/rsi/runtime/factory.py", "src/rsi/providers/factory.py",
    "src/rsi/harness/loader.py", "src/rsi/environments/task_providers.py",
    "src/rsi/environments/registry.py", "src/rsi/training/hf_reference.py",
    "src/rsi/config.py",
]
digests, h = {}, hashlib.sha256()
for rel in files:
    d = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    digests[rel] = d
    h.update(d.encode())
snap = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files": digests, "combined_digest": h.hexdigest()}
Path(sys.argv[1], "code_snapshot.json").write_text(json.dumps(snap, indent=2))
print("  code snapshot:", snap["combined_digest"][:16], f"({len(files)} files)")
PY
echo "== STAGE 0/7 DONE =="

echo "== STAGE 1/7: alfworld dep chain =="
export RSI_DEPS_MIN_GPUS="${RSI_DEPS_MIN_GPUS:-2}"
bash "$RSI_ROOT/scripts/_deps_alfworld_chain.sh"
echo "== STAGE 1/7 DONE =="

echo "== STAGE 2/7: model pre-copy (27B ~52G) =="
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"
echo "== STAGE 2/7 DONE =="

echo "== STAGE 3/7: runtime config staging + data prepare/validate =="
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/runtime_alfworld_v2_confirm.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$CAMPAIGN_ID"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
assert cfg["suite"]["split_manifest"] == "data/splits/e1_alfworld_v2_confirm.json"
assert cfg["runtime"]["profile"] == "react_zero_shot_v1"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("  cfg ready:", cfg["campaign_id"])
PY
python -m rsi.cli data prepare --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['alfworld'])"
python -m rsi.cli data validate --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"
echo "== STAGE 3/7 DONE =="

echo "== STAGE 4/7: bank identity checks (fail-loud) =="
python3 - "$CHAMPION" "$CONVERTED" <<'PY'
import json, sys
raw = json.load(open(sys.argv[1]))
assert raw["bank_digest"].startswith("7e1ee5ec"), raw["bank_digest"]
assert raw.get("bank_dir"), "champion json has no bank_dir"
print("  veto champion verified:", raw["candidate_id"][:12], raw["bank_digest"][:16])
man = json.load(open(sys.argv[2] + "/manifest.json"))
assert man["extra"]["guidance_adapter_version"] == "predecision_guidance_v1_27b", man["extra"]
assert man["extra"]["source_champion"].startswith("83ae9fdf"), man["extra"]
print("  converted bank verified:", man["bank_id"])
PY
echo "== STAGE 4/7 DONE =="

echo "== STAGE 5/7: provider pre-warm (builds alfworld load cache once — avoids dual-build race of parallel arms) =="
python3 - <<'PY'
import sys
sys.path.insert(0, "src")
from rsi.environments.registry import global_registry
provider = global_registry().get("alfworld").task_provider_factory()
pool = list(provider.public_tasks("work_train"))
assert pool, "empty work_train pool"
print(f"  pre-warm ok: {len(pool)} games in load cache")
PY
echo "== STAGE 5/7 DONE =="

echo "== STAGE 6/7: teacher-signal audits — v2 paired code, one PROCESS per bank, parallel on 2 GPUs =="
run_audit () {  # $1 = tag (veto|guid), $2 = bank ref, $3 = cuda device index
  local TAG="$1" BANK="$2" GPU="$3"
  if python3 - "$OUT_ROOT" "$TAG" "$AUDIT_TASKS" <<'PY'
import json, os, sys
p = f"{sys.argv[1]}/teacher_signal_audit_alfworld_{sys.argv[2]}.json"
ok = False
if os.path.isfile(p):
    d = json.load(open(p))
    a = d.get("audit") or {}
    ok = (d.get("schema") == "teacher_signal_audit_v2_paired"
          and d.get("boundary_version") == "pre_sample_v1"
          and d.get("scoring_version") == "decision_scoring_paired_v1"
          and a.get("n_tasks") == int(sys.argv[3])
          and (a.get("n_scored") or 0) > 0)
sys.exit(0 if ok else 1)
PY
  then
    echo "[skip-env] audit $TAG already done with v2 stamps ($AUDIT_TASKS tasks, scored>0)"
    return 0
  fi
  echo "[audit] running bank=$TAG ($AUDIT_TASKS tasks) on cuda:$GPU pid=$$"
  AUDIT_TAG="$TAG" AUDIT_BANK="$BANK" AUDIT_TASKS_N="$AUDIT_TASKS" \
  AUDIT_OUT="$OUT_ROOT" AUDIT_MODEL="$MODEL_LOCAL" AUDIT_CFG="$RUNTIME_CFG" \
  CUDA_VISIBLE_DEVICES="$GPU" \
    python3 - <<'PYEOF'
import os, sys, yaml
sys.path.insert(0, "src")
from pathlib import Path
from rsi.config import load_config
from rsi.opd.teacher_audit import run_teacher_signal_audit

TAG = os.environ["AUDIT_TAG"]
bank_ref = os.environ["AUDIT_BANK"]
N_TASKS = int(os.environ["AUDIT_TASKS_N"])
OUT_ROOT = Path(os.environ["AUDIT_OUT"])
raw = yaml.safe_load(open(os.environ["AUDIT_CFG"]))
raw["policy"]["model_path"] = os.environ["AUDIT_MODEL"]
raw.setdefault("execution", {})["runs_root"] = "runs"
raw["training"]["require_teacher_readiness"] = False  # audit is scoring-only
raw["seed"] = 17
tmp_cfg = OUT_ROOT / f"audit_cfg_alfworld_{TAG}.yaml"
tmp_cfg.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
cfg = load_config(str(tmp_cfg))
audit = run_teacher_signal_audit(
    domain="alfworld",
    cfg=cfg,
    bank_ref=bank_ref,
    out_path=OUT_ROOT / f"teacher_signal_audit_alfworld_{TAG}.json",
    n_tasks=N_TASKS,
    max_decisions_per_episode=8,
    max_control_decisions=24,
    seed=17,
)
a = audit.to_json()
print(f"[gate:alfworld/{TAG}] coverage={a['teacher_valid_token_coverage']:.3f} "
      f"delta_abs_mean={a['delta_abs_mean']:.4f} "
      f"control_abs={a['empty_bank_control_abs_mean']:.5f} "
      f"changed_view={a['teacher_changed_view_rate']:.3f} "
      f"pos_frac={a['gap_positive_frac']:.3f} neg_frac={a['gap_negative_frac']:.3f}",
      flush=True)
PYEOF
}

( run_audit veto "$CHAMPION" 0 ) > "$OUT_ROOT/_audit_veto.log" 2>&1 &
PID_V=$!
( run_audit guid "$CONVERTED" 1 ) > "$OUT_ROOT/_audit_guid.log" 2>&1 &
PID_G=$!
RC_V=0; wait "$PID_V" || RC_V=$?
RC_G=0; wait "$PID_G" || RC_G=$?
if [ "$RC_V" -ne 0 ]; then echo "FATAL: veto audit arm failed rc=$RC_V"; tail -30 "$OUT_ROOT/_audit_veto.log"; fi
if [ "$RC_G" -ne 0 ]; then echo "FATAL: guid audit arm failed rc=$RC_G"; tail -30 "$OUT_ROOT/_audit_guid.log"; fi
[ "$RC_V" -eq 0 ] && [ "$RC_G" -eq 0 ] || exit 1
echo "== STAGE 6/7 DONE: both arms completed =="

echo "== STAGE 7/7: verifier (fail-loud, §6.3 fingerprints) -> audit_verdict.json =="
python3 - "$OUT_ROOT" "$AUDIT_TASKS" <<'PYEOF'
import glob, json, sys
from pathlib import Path

out = Path(sys.argv[1])
expected_tasks = int(sys.argv[2])
checks, fails = [], []

def chk(name, cond, detail=""):
    (checks if cond else fails).append(f"{'PASS' if cond else 'FAIL'} {name} {detail}".strip())
    if not cond:
        print(f"  FAIL {name} {detail}", flush=True)

snap = json.load(open(out / "code_snapshot.json"))
res = {}
for tag in ("veto", "guid"):
    p = out / f"teacher_signal_audit_alfworld_{tag}.json"
    d = json.load(open(p))
    a = d.get("audit") or {}
    res[tag] = d
    chk(f"{tag} schema==v2_paired", d.get("schema") == "teacher_signal_audit_v2_paired", str(d.get("schema")))
    chk(f"{tag} scoring_version", d.get("scoring_version") == "decision_scoring_paired_v1", str(d.get("scoring_version")))
    chk(f"{tag} boundary==pre_sample_v1", d.get("boundary_version") == "pre_sample_v1", str(d.get("boundary_version")))
    chk(f"{tag} n_tasks=={expected_tasks}", a.get("n_tasks") == expected_tasks, str(a.get("n_tasks")))
    chk(f"{tag} n_scored>0", (a.get("n_scored") or 0) > 0, str(a.get("n_scored")))
    chk(f"{tag} n_pair_decisions>0", (d.get("n_pair_decisions") or 0) > 0, str(d.get("n_pair_decisions")))
    chk(f"{tag} coverage>=0.95", (a.get("teacher_valid_token_coverage") or 0) >= 0.95, str(a.get("teacher_valid_token_coverage")))
    # r2 verifier fix (2026-11-27): products made before the audit formula fix
    # carry a stale teacher_changed_view_rate (denominator double-counted
    # matched decisions — an adds-nothing bank reported 0.5).  Recompute from
    # the stored raw counts; gate on the recomputed value.
    n_elig = a.get("n_eligible") or 0
    matches = a.get("teacher_prefix_matches_student") or 0
    cv_rec = (1.0 - matches / n_elig) if n_elig else None
    res[tag]["_cv_recomputed"] = cv_rec
    if tag == "guid":
        # converted bank = always-on predecision guidance: it MUST change
        # every eligible decision's view (real coverage gate).
        chk(f"{tag} changed_view>=0.99 (recomputed)",
            cv_rec is not None and cv_rec >= 0.99,
            f"stored={a.get('teacher_changed_view_rate')} recomputed={cv_rec}")
    else:
        # veto arm: NO changed_view gate.  The champion bank is reactive and
        # legitimately may add no decision-pre guidance; its dead/alive call
        # rides on veto_dead (delta vs control), not on this rate.
        print(f"  INFO veto changed_view stored={a.get('teacher_changed_view_rate')} "
              f"recomputed={cv_rec} (no gate)", flush=True)
    ctrl = a.get("empty_bank_control_abs_mean") or 1.0
    chk(f"{tag} control_abs<=0.02", ctrl <= 0.02, str(ctrl))
    bd = d.get("bank_digest") or ""
    chk(f"{tag} bank_digest is sha256", len(bd) == 64 and all(c in "0123456789abcdef" for c in bd), bd[:16])
chk("bank digests DIFFER", (res["veto"].get("bank_digest") != res["guid"].get("bank_digest")))

dv = (res["veto"].get("audit") or {}).get("delta_abs_mean")
dg = (res["guid"].get("audit") or {}).get("delta_abs_mean")
cv = (res["veto"].get("audit") or {}).get("empty_bank_control_abs_mean") or 0.0
cg = (res["guid"].get("audit") or {}).get("empty_bank_control_abs_mean") or 0.0
ctrl = max(cv, cg)
verdict_extra = {
    "veto_delta_abs_mean": dv, "guid_delta_abs_mean": dg, "control_abs_mean": ctrl,
    "veto_dead": dv is not None and dv <= max(2 * ctrl, 0.01),
    "guid_alive": dg is not None and dg > max(5 * ctrl, 0.05),
    "conversion_lift_ratio": (dg / dv) if (dv and dv > 0) else None,
    "changed_view_stored_vs_recomputed": {
        t: {"stored": (res[t].get("audit") or {}).get("teacher_changed_view_rate"),
            "recomputed": res[t].get("_cv_recomputed")} for t in ("veto", "guid")
    },
    "note": "veto_dead/guid_alive are §5.4-1 heuristic labels, not pass/fail gates; "
            "r2 paired scoring (smoke): champion bank adds NO decision-pre guidance "
            "(guided prefix == student prompt on all eligible decisions) so veto gap==0 "
            "is structural and veto_dead is real; guid (converted) bank changes every "
            "view. v1 'veto bank ALIVE' was the old-boundary artifact — see record.",
}
(out / "conversion_verdict.json").write_text(json.dumps(verdict_extra, indent=2))
print("CONVERSION VERDICT:", json.dumps(verdict_extra))

# determinism cross-check (record-only): r1-formal guid arm ran the SAME v2
# code (launched 16:12:26 > F11 15:06); its delta should match ours closely.
r1g = sorted(glob.glob("/mnt/songzijun/Capability_Evolution/RSI/runs/"
                       "teacher_audit_27b_20261127_formal/teacher_signal_audit_alfworld_guid.json"))
cross = None
if r1g:
    d1 = json.load(open(r1g[0]))
    if d1.get("schema") == "teacher_signal_audit_v2_paired":
        g1 = (d1.get("audit") or {}).get("delta_abs_mean")
        cross = {"r1_guid_delta_abs_mean": g1, "r2_guid_delta_abs_mean": dg,
                 "abs_diff": abs((g1 or 0) - (dg or 0))}
        print("CROSS-CHECK r1-formal guid (same v2 code):", json.dumps(cross))

ok = not fails
payload = {
    "ok": ok, "mode": "smoke" if expected_tasks == 8 else "formal",
    "expected_tasks": expected_tasks, "seed": 17,
    "checks": checks, "failures": fails,
    "code_snapshot_combined": snap["combined_digest"],
    "bank_digests": {t: res[t].get("bank_digest") for t in res},
    "policy_ids": {t: res[t].get("policy_id") for t in res},
    "created": {t: res[t].get("created") for t in res},
    "cross_check_vs_r1_formal_guid": cross,
    "conversion": verdict_extra,
}
(out / "audit_verdict.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
print(f"verdict written: {out / 'audit_verdict.json'} | ok = {ok} | "
      f"{len(checks)} pass / {len(fails)} fail")
if not ok:
    print("FATAL: 27B AUDIT R2 VERIFIER FAILED", flush=True)
    sys.exit(1)
print("27B AUDIT R2 GREEN", flush=True)
PYEOF
echo "== STAGE 7/7 DONE =="

echo "=== 27B AUDIT R2 GREEN (mode=$([ "$SMOKE" = 1 ] && echo smoke || echo formal) tasks=$AUDIT_TASKS) ==="
echo "27B audit r2 END"
