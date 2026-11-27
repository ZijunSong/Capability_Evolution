#!/bin/bash
# ALFWorld Qwen3.5-27B self-evolve HARNESS chain (2026-11-27).
# Completes the 27B harness asset line the 9B line already proved:
#   STAGE 1  fresh confirm_h: H0 minimal vs frozen 27B champion 83ae9fdf
#            (bank 7e1ee5ec, gen0 macro 0.833) — paired panel, ΔH gates per
#            guide §5.3 (delta>0 => GAIN_CONFIRMED_ALIGNMENT_PENDING; CI
#            crossing zero => UNRESOLVED_INTERVAL reported honestly).
#   STAGE 2  teacher-signal audit (§5.3) of the VETO-ONLY champion bank —
#            expected DEAD gap (9B precedent: delta 0.0013 < control 0.0017).
#   STAGE 3  teacher-signal audit of the §5.4-1 CONVERTED pre-decision bank
#            (banks/alfworld_bank_adv_v1_27b, digest 4e0ebdf9) — expected
#            ALIVE gap (9B converted precedent: 0.151 >> control).
# Not training: policy stays frozen; produces the 27B adv-bank asset + formal
# evidence for the 27B T3am launch decision.
# Panels: in-process multiprocess panel, workers=8 (E1 evolve 27B 8-worker
# panel production precedent), model bf16 single-GPU per worker (E1 precedent).
# SMOKE mode: RSI_SMOKE=1 shrinks panel to 4 groups / audit to 8 tasks.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
RUNTIME_CFG=$RSI_ROOT/configs/runtime_alfworld_confirm_27b_r1.yaml
OUT_ROOT=runs/teacher_audit_27b_20261127
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"

SMOKE="${RSI_SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  PANEL_GROUPS=4; AUDIT_TASKS=8; PANEL_WORKERS=2
  echo "== SMOKE mode: panel=$PANEL_GROUPS groups, audit=$AUDIT_TASKS tasks, workers=$PANEL_WORKERS =="
else
  PANEL_GROUPS=24; AUDIT_TASKS=64; PANEL_WORKERS=8
fi

echo "== dep preflight (proven alfworld chain) =="
export RSI_DEPS_MIN_GPUS="${RSI_DEPS_MIN_GPUS:-8}"
bash "$RSI_ROOT/scripts/_deps_alfworld_chain.sh"

echo "== model pre-copy (27B ~52G) =="
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"

echo "== runtime config (v2 confirm manifest + frozen 27B champion) =="
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/configs/runtime_alfworld_v2_confirm.yaml"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "alfworld_confirm_27b_r1"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
assert cfg["suite"]["split_manifest"] == "data/splits/e1_alfworld_v2_confirm.json"
assert cfg["runtime"]["profile"] == "react_zero_shot_v1"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("cfg ready:", cfg["campaign_id"], "| manifest:", cfg["suite"]["split_manifest"])
PY

echo "== data prepare / validate =="
python -m rsi.cli data prepare --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok') and d.get('frozen'), d; print('  prepare frozen:', d['domains']['alfworld'])"
python -m rsi.cli data validate --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  validate ok')"

echo "== bank identity checks (fail-loud) =="
CHAMPION=$RSI_ROOT/runs/e1_alfworld_27b_r5/evolve/champion.json
CONVERTED=$RSI_ROOT/banks/alfworld_bank_adv_v1_27b
python3 - "$CHAMPION" "$CONVERTED" <<'PY'
import json, sys
raw = json.load(open(sys.argv[1]))
assert raw["bank_digest"].startswith("7e1ee5ec"), raw["bank_digest"]
print("veto champion verified:", raw["candidate_id"][:12], raw["bank_digest"][:16])
man = json.load(open(sys.argv[2] + "/manifest.json"))
assert man["extra"]["guidance_adapter_version"] == "predecision_guidance_v1_27b", man["extra"]
assert man["extra"]["source_champion"].startswith("83ae9fdf"), man["extra"]["source_champion"]
print("converted bank verified:", man["bank_id"], "gate rule from", man["extra"]["source_champion"][:12])
PY

echo "== STAGE 1: fresh confirm H0 vs frozen champion 83ae9fdf ($PANEL_GROUPS groups, $PANEL_WORKERS workers) =="
python -m rsi.cli confirm-harness --config "$RUNTIME_CFG" --bank "$CHAMPION" \
  --panel-per-domain "$PANEL_GROUPS" --workers "$PANEL_WORKERS" 2>&1 | tail -60

CONFIRM_DIR=$RSI_ROOT/runs/alfworld_confirm_27b_r1
python3 - "$RSI_ROOT" "$CONFIRM_DIR" <<'PY'
import glob, json, sys
root, confirm_dir = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(f"{confirm_dir}/confirm_h/confirm_h_r*.json"))
assert files, "no confirm report"
r = json.load(open(files[-1]))
out = {
    "delta_h_macro_value": r.get("delta_h_macro"),
    "delta_h_macro_strict": r.get("delta_h_macro_strict"),
    "wins_losses_ties": r.get("wins_losses_ties"),
    "strict_wins_losses_ties": r.get("strict_wins_losses_ties"),
    "n_paired": sum(d.get("n_paired", 0) for d in (r.get("domains") or {}).values()),
    "interpretation": (r.get("interpretation") or "")[:200],
    "honest_label": (
        "GAIN_CONFIRMED_ALIGNMENT_PENDING" if (r.get("delta_h_macro_strict") or 0) > 0
        else "NO_CONFIRMED_GAIN_ON_THIS_PANEL"
    ),
}
print("CONFIRM VERDICT:", json.dumps(out, ensure_ascii=False))
with open(f"{confirm_dir}/confirm_verdict.json", "w") as f:
    json.dump(out, f, indent=2)
PY

echo "== STAGE 2+3: teacher-signal audits (veto bank + converted bank) =="
python3 - <<PYEOF
import sys, yaml
sys.path.insert(0, "src")
from pathlib import Path
from rsi.config import load_config
from rsi.opd.teacher_audit import run_teacher_signal_audit

MODEL = "$MODEL_LOCAL"
OUT_ROOT = Path("$OUT_ROOT")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
N_TASKS = $AUDIT_TASKS

JOBS = [
    ("veto", "$CHAMPION"),       # original 27B champion (veto-only) — expect DEAD gap
    ("guid", "$CONVERTED"),      # §5.4-1 converted bank — expect ALIVE gap
]

results = {}
for tag, bank_ref in JOBS:
    raw = yaml.safe_load(open("$RUNTIME_CFG"))
    raw["policy"]["model_path"] = MODEL
    raw.setdefault("execution", {})["runs_root"] = "runs"
    raw["training"]["require_teacher_readiness"] = False  # audit is scoring-only
    raw["seed"] = 17
    tmp_cfg = OUT_ROOT / f"audit_cfg_alfworld_{tag}.yaml"
    tmp_cfg.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    cfg = load_config(str(tmp_cfg))
    audit = run_teacher_signal_audit(
        domain="alfworld",
        cfg=cfg,
        bank_ref=bank_ref,
        out_path=OUT_ROOT / f"teacher_signal_audit_alfworld_{tag}.json",
        n_tasks=N_TASKS,
        max_decisions_per_episode=8,
        max_control_decisions=24,
        seed=17,
    )
    a = audit.to_json()
    results[tag] = a
    print(f"[gate:alfworld/{tag}] coverage={a['teacher_valid_token_coverage']:.3f} "
          f"delta_abs_mean={a['delta_abs_mean']:.4f} "
          f"control_abs={a['empty_bank_control_abs_mean']:.5f} "
          f"changed_view={a['teacher_changed_view_rate']:.3f} "
          f"pos_frac={a['gap_positive_frac']:.3f} neg_frac={a['gap_negative_frac']:.3f}",
          flush=True)

# conversion verdict: the whole point of §5.4-1
dv = results["veto"]["delta_abs_mean"]
dg = results["guid"]["delta_abs_mean"]
ctrl = max(results["veto"]["empty_bank_control_abs_mean"],
           results["guid"]["empty_bank_control_abs_mean"])
verdict = {
    "veto_delta_abs_mean": dv,
    "guid_delta_abs_mean": dg,
    "control_abs_mean": ctrl,
    "veto_dead": dv <= max(2 * ctrl, 0.01),
    "guid_alive": dg > max(5 * ctrl, 0.05),
    "conversion_lift_ratio": (dg / dv) if dv > 0 else None,
}
(OUT_ROOT / "conversion_verdict.json").write_text(json.dumps(verdict, indent=2))
print("CONVERSION VERDICT:", json.dumps(verdict))
print("AUDIT DONE ->", OUT_ROOT)
PYEOF

echo "== SELF-EVOLVE HARNESS CHAIN COMPLETE =="
