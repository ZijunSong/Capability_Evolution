#!/usr/bin/env bash
# ALFWorld eval-fill gap evals (8 GPU, 2026-12-01).
# Purpose: fill the §-marked missing cells in /mnt/songzijun/实验结果.md —
# the 9B teacher / 27B student / 27B teacher absolute scores on the SAME
# 134 final_test pool x 3 seeds the threearm line used, so every row of the
# table is same-pool same-seed comparable.
#
# 口径 (frozen before submission):
#   * base model, NO adapter (these are "before training" rows).
#   * student cell  = --harness minimal  (same as every other row in the table).
#   * teacher cell  = --harness bank + the CONFIRM-PANEL-SOURCE champion bank:
#       9B  -> runs/e1_alfworld_9b_r5/evolve/champion.json  (c31e0e88, +45.83pp panel)
#       27B -> runs/e1_alfworld_27b_r5/evolve/champion.json (7e1ee5ec, +12.5pp panel)
#     NOT the adv/converted training banks — the teacher is the evolved
#     champion harness, and the confirm panels measured exactly this bank.
#   * runtime cfg built from the SAME base yaml the trained rows used
#     (configs/rsi_alfworld_react_{9b,27b}_v3.yaml) -> same runtime, only
#     harness differs. NOT the confirm panel's own cfg (24 tasks, different
#     file) — that stays a panel reference, never a 134-task cell.
#
# Env (set by the queue imageCommand):
#   EVAL_MODEL    9b | 27b
#   EVAL_HARNESS  minimal | bank
#   EVAL_SEEDS    space-separated formal seeds, e.g. "42" or "123 2024"
#
# Convergence contract: per-cell eval dir runs/eval_evalfill_alfworld_<model>_<harness>/eval/
# holds only THIS cell's files (filename carries harness tag + bank digest +
# policy digest, so cells can never collide). The report runs/
# evalfill_alfworld_<model>_<harness>_report.json is written ONLY when all 3
# formal seeds are present (rows == 3) — a seed-42 smoke job therefore never
# produces a report and never masquerades as formal (its eval artifact is
# still a legitimate formal seed file that phase-2 jobs converge on).
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
cd "$RSI_ROOT"
# rsi.cli is a src-layout package — without this, `python3 -m rsi.cli` dies
# with ModuleNotFoundError (afzse/8z6gv burn, 2026-12-01). Mirrors the main
# training entry's line 44.
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
MODEL="${EVAL_MODEL:?FATAL: EVAL_MODEL required (9b|27b)}"
HARNESS="${EVAL_HARNESS:?FATAL: EVAL_HARNESS required (minimal|bank)}"
SEEDS="${EVAL_SEEDS:?FATAL: EVAL_SEEDS required}"
case "$MODEL" in
  9b)
    MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
    MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
    BASE_CFG=configs/rsi_alfworld_react_9b_v3.yaml
    BANK_EXPECT=c31e0e88
    ;;
  27b)
    MODEL_SRC=/mnt/songzijun/models/Qwen3.5-27B
    MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-27B
    BASE_CFG=configs/rsi_alfworld_react_27b_v3.yaml
    BANK_EXPECT=7e1ee5ec
    ;;
  *) echo "FATAL: bad EVAL_MODEL '$MODEL'"; exit 1 ;;
esac
EVAL_CID="eval_evalfill_alfworld_${MODEL}_${HARNESS}"
if [ "$HARNESS" = "bank" ]; then
  BANK="$RSI_ROOT/runs/e1_alfworld_${MODEL}_r5/evolve/champion.json"
  [ -f "$BANK" ] || { echo "FATAL: champion bank missing: $BANK"; exit 1; }
  BANK_ARGS=(--bank "$BANK")
else
  BANK=""
  BANK_ARGS=()
fi
_RSI_SCRIPTS_LOCAL=/tmp/rsi_evalfill_scripts
step(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $* ==="; }

step "evalfill model=$MODEL harness=$HARNESS seeds=[$SEEDS] bank=${BANK:-none} STAGE 1/5: alfworld dep chain"
bash "$_RSI_SCRIPTS_LOCAL/_deps_alfworld_chain.sh" || { step "FATAL: alfworld dep chain failed"; exit 1; }
rm -rf ~/.cache/tilelang ~/.cache/tvm ~/.tilelang 2>/dev/null || true
step "STAGE 1/5 DONE: deps ready"

step "STAGE 2/5: model pre-copy -> $MODEL_LOCAL"
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
step "STAGE 2/5 DONE"

step "STAGE 3/5: eval runtime cfg (same construction as the trained rows) + bank identity"
RUNTIME_CFG="/tmp/rsi_evalfill_${MODEL}_${HARNESS}.yaml"
export ALFWORLD_DATA=/mnt/songzijun/datasets/alfworld
python3 - "$RUNTIME_CFG" "$EVAL_CID" "$BASE_CFG" << PYEOF
import yaml
cfg = yaml.safe_load(open("$RSI_ROOT/$BASE_CFG"))
cfg["policy"]["model_path"] = "$MODEL_LOCAL"
cfg["campaign_id"] = "$EVAL_CID"
cfg["execution"]["runs_root"] = "$RSI_ROOT/runs"
# absolute split path: relative paths resolve against the /tmp cfg dir
cfg["suite"]["split_manifest"] = "$RSI_ROOT/data/splits/e1_alfworld_v2_confirm.json"
yaml.safe_dump(cfg, open("$RUNTIME_CFG", "w"), sort_keys=False, allow_unicode=True)
print("eval cfg ready:", "$EVAL_CID", "profile:", cfg["runtime"]["profile"])
PYEOF
python3 -m rsi.cli data prepare --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  eval prepare ok')"
python3 -m rsi.cli data validate --config "$RUNTIME_CFG" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d.get('ok'), d; print('  eval validate ok')"
if [ "$HARNESS" = "bank" ]; then
  # fail-loud bank identity (r7 rule: succeed != the intended signal ran —
  # assert the digest BEFORE burning 134 tasks)
  python3 - "$BANK" "$BANK_EXPECT" << 'PYBANK'
import sys
from rsi.evaluation.service import resolve_bank
b = resolve_bank("bank", sys.argv[1])
assert b.bank_digest.startswith(sys.argv[2]), f"bank digest {b.bank_digest[:16]} != expected {sys.argv[2]}"
print("  bank identity ok:", b.bank_digest[:16])
PYBANK
fi
RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json python3 - << 'PY'
import sys, time
sys.path.insert(0, "src")
from rsi.environments.task_providers import AlfWorldTaskProvider
t0 = time.time()
p = AlfWorldTaskProvider()
n = len(p.public_tasks("final_test"))
print(f"prewarm done: {time.time()-t0:.0f}s n_final_test={n}", flush=True)
assert n > 0
PY
export RSI_ALFWORLD_LOAD_CACHE=/tmp/rsi_alfworld_load_cache.json
export RSI_PANEL_WORKERS="${RSI_PANEL_WORKERS:-8}"
export RSI_ALFWORLD_OUT="/tmp/rsi_alfworld_out_evalfill_${MODEL}_${HARNESS}"
mkdir -p "$RSI_ALFWORLD_OUT"
# NO adapter here: base model eval — RSI_POLICY_ADAPTER deliberately unset.
step "STAGE 3/5 DONE"

for SEED in $SEEDS; do
  step "STAGE 4/5: eval seed $SEED (134 final_test, harness=$HARNESS, base model)"
  set +e
  python3 -m rsi.cli eval --config "$RUNTIME_CFG" --harness "$HARNESS" "${BANK_ARGS[@]}" --split final_test --seed "$SEED" \
    2>&1 | tee "/tmp/rsi_evalfill_${MODEL}_${HARNESS}_s${SEED}.log" | tail -6
  RC=${PIPESTATUS[0]}
  set -e
  step "eval seed $SEED exit rc=$RC"
  [ "$RC" = "0" ] || { step "FATAL: eval failed seed=$SEED"; exit 1; }
  python3 - "$EVAL_CID" "$SEED" "$HARNESS" << 'PYDEDUP'
import glob, json, os, sys
eval_cid, seed, harness = sys.argv[1], sys.argv[2], sys.argv[3]
base = f"/mnt/songzijun/Capability_Evolution/RSI/runs/{eval_cid}/eval/"
mine = sorted(glob.glob(base + f"eval_final_test_{harness}_*_{seed}_*.json"),
              key=os.path.getmtime)
def valid(fp):
    try:
        return json.load(open(fp)).get("ok") is True
    except Exception:
        return False
valid_mine = [f for f in mine if valid(f)]
for f in valid_mine[1:]:  # retry/concurrent duplicates: keep oldest valid
    os.remove(f)
    print("  dedupe: removed duplicate", os.path.basename(f))
print(f"  seed {seed}: {len(valid_mine)} valid file(s) kept: "
      f"{[os.path.basename(f) for f in valid_mine[:1]]}")
PYDEDUP
done
step "STAGE 4/5 DONE (all seeds: $SEEDS)"

step "STAGE 5/5: collect (report only when all 3 formal seeds present)"
python3 - "$EVAL_CID" "$MODEL" "$HARNESS" "$RSI_ROOT" "$BASE_CFG" << 'PYCOLLECT'
import glob, json, os, statistics, sys
eval_cid, model, harness, root, base_cfg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
base = f"{root}/runs/{eval_cid}/eval/"
rows = []
for fp in sorted(glob.glob(base + f"eval_final_test_{harness}_*.json")):
    try:
        d = json.load(open(fp))
    except Exception:
        continue  # torn/in-flight file
    if d.get("ok") is not True:
        continue
    r = d.get("result", {})
    doms = r.get("suite", {}).get("domains", [])
    costs = r.get("costs", {})
    if not doms:
        continue
    dom = doms[0]
    rows.append({"file": os.path.basename(fp), "seed": d.get("seed"),
                 "harness": d.get("harness"), "bank_digest": (d.get("bank_digest") or "")[:8],
                 "policy_digest": str(d.get("policy_digest", ""))[:16],
                 "n": dom.get("n"), "score": round(dom.get("score", 0), 4),
                 "nonzero": sum(1 for v in dom.get("per_task", {}).values() if v > 0),
                 "avg_output_tokens": round(costs.get("actor_output_tokens", 0) / max(costs.get("n_tasks", 1), 1))})
if len(rows) != 3:
    print(f"[collect skipped] rows={len(rows)} (need 3) — remaining seeds in flight "
          "or this is the seed-42 smoke job; a later job's collector writes the report")
    sys.exit(0)
skipped = []
for fp in sorted(glob.glob(base + f"eval_final_test_{harness}_*.json")):
    try:
        d = json.load(open(fp))
    except Exception:
        continue
    for dom_name, reason in (d.get("result", {}).get("skipped_domains", {}) or {}).items():
        skipped.append(f"{os.path.basename(fp)}: {dom_name}: {str(reason)[:120]}")
if skipped:
    print("[FATAL] skipped domains present:", *skipped, sep="\n  ", file=sys.stderr); sys.exit(1)
if any(r_["n"] == 0 for r_ in rows):
    print("[FATAL] hard gate failed: n==0 present", file=sys.stderr); sys.exit(1)
if rows[0]["n"] != 134:
    print(f"[FATAL] pool-size gate failed: n={rows[0]['n']} != 134", file=sys.stderr); sys.exit(1)
rows.sort(key=lambda r_: (r_["seed"] is None, r_["seed"]))
scores = [r_["score"] for r_ in rows]
toks = [r_["avg_output_tokens"] for r_ in rows]
mean = statistics.fmean(scores)
std = statistics.stdev(scores) if len(scores) > 1 else 0.0
tok_mean = statistics.fmean(toks)
tok_std = statistics.stdev(toks) if len(toks) > 1 else 0.0
if harness == "bank":
    bank_ref = f"{root}/runs/e1_alfworld_{model}_r5/evolve/champion.json"
    cell = "teacher_before_training"
else:
    bank_ref = None
    cell = "student_before_training"
rep = {
    "ok": True, "model": model, "cell": cell,
    "mode": "formal_baseline_eval",
    "harness": harness,
    "bank_ref": bank_ref,
    "bank_digest": rows[0]["bank_digest"],
    "policy_digest": rows[0]["policy_digest"],
    "adapter": None,
    "base_cfg": base_cfg,
    "eval_cid": eval_cid,
    "eval": {"n_tasks": rows[0]["n"], "seeds": [r_["seed"] for r_ in rows],
             "per_seed": rows, "mean": round(mean, 4), "std_sample": round(std, 4),
             "avg_output_tokens_mean": round(tok_mean), "avg_output_tokens_std": round(tok_std)},
    "references": {
        "9b_student_before_archive": "runs/eval_baseline_alfworld_9b_20261126 (minimal, 4 seeds, 20.71±2.23)",
        "9b_adv_bank_archive": "runs/eval_baseline_alfworld_9b_20261126 (bank harness with banks/alfworld_bank_adv_v1 8d1f0e01 — DIFFERENT bank, training-signal form, NOT this cell's champion口径)",
        "9b_confirm_panel": "runs/alfworld_confirm_r1 (+45.83pp, 24-task paired panel, champion c31e0e88)",
        "27b_confirm_panel": "runs/alfworld_confirm_27b_r1_formal (+12.5pp, 24-task paired panel, champion 7e1ee5ec)",
    },
    "provenance": {"purpose": "gap-fill § rows of /mnt/songzijun/实验结果.md (user order 2026-12-01: §标注的几行缺失值都帮我测评一下)",
                   "entry": "scripts/entry_evalfill_alfworld_8gpu_20261201_r1.sh",
                   "split_manifest": "data/splits/e1_alfworld_v2_confirm.json final_test=134",
                   "eval_seeds": [42, 123, 2024],
                   "runtime": "same base yaml as the trained threearm rows; only harness differs"},
}
os.makedirs(f"{root}/runs/{eval_cid}", exist_ok=True)
with open(f"{root}/runs/{eval_cid}/eval_summary.json", "w") as f:
    json.dump(rows, f, indent=1)
rp = f"{root}/runs/evalfill_alfworld_{model}_{harness}_report.json"
with open(rp, "w") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)
for r_ in rows:
    print("seed", r_["seed"], "score=%.4f" % r_["score"], "nz=%s/%s" % (r_["nonzero"], r_["n"]),
          "tok/task=%s" % r_["avg_output_tokens"])
print(f"EVALFILL {model} {harness}: mean={mean:.4f} std={std:.4f} tokens/task={tok_mean:.0f}±{tok_std:.0f} over {len(rows)} seeds (n={rows[0]['n']})")
print(f"report -> {rp}")
PYCOLLECT
step "evalfill DONE (model=$MODEL harness=$HARNESS seeds=[$SEEDS])"
echo "evalfill END"
