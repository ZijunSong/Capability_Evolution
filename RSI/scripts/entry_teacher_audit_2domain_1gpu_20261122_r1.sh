#!/bin/bash
# Teacher-signal audit (guide §5.3) — WebShop + ALFWorld, 1 GPU each.
# NOT training: scores student sampled actions under champion-bank teacher
# prefixes, writes teacher_signal_audit.json per domain.
# Fail-loud: audit result feeds the T0/T2/T3 launch decision.
set -euo pipefail
RSI_ROOT=/mnt/songzijun/Capability_Evolution/RSI
MODEL_SRC=/mnt/songzijun/models/Qwen3.5-9B
MODEL_LOCAL=/tmp/rsi_models/Qwen3.5-9B
export PYTHONPATH="$RSI_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$RSI_ROOT"
export RSI_WEBSHOP_FULL_ALLOW=1

# ------------------------------------------------------- domain dep chains
# r2 lesson: the image python lacks the domain engines entirely — reuse the
# PROVEN trainverify dep chains verbatim (webshop eval-r12 chain incl.
# torch==2.10.0/tf5.17/pyserini==2.0.0 re-pin + cleantext/spacy tgz +
# web_agent_site unpack + symlinks; alfworld e1 chain incl. fla/triton/tilelang
# pins + textworld/alfworld/fast-downward).  Both are 1-GPU safe.
# webshop WebAgentTextEnv import chain touches openai: refuses to import
# without a non-empty key (r6 lesson from the T0 entries; the audit r6
# webshop arm lost all 64 episodes to exactly this)
export OPENAI_API_KEY="${OPENAI_API_KEY:-***********-***-*******-******}"
export RSI_DEPS_MIN_GPUS=1  # audit runs on a single GPU
bash "$RSI_ROOT/scripts/_deps_webshop_chain.sh"
bash "$RSI_ROOT/scripts/_deps_alfworld_chain.sh"

# -------------------------------------------------------- model pre-copy
if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
du -sh "$MODEL_LOCAL"

python3 -c "import torch; assert torch.cuda.is_available(), 'audit needs a GPU'; print('audit GPU:', torch.cuda.get_device_name(0))"

python3 - << 'PYEOF'
import sys, yaml
sys.path.insert(0, "src")
from pathlib import Path
from rsi.config import load_config
from rsi.opd.teacher_audit import run_teacher_signal_audit

MODEL = "/tmp/rsi_models/Qwen3.5-9B"
OUT_ROOT = Path("runs/teacher_audit_2domain_20261122")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

JOBS = [
    ("webshop", "configs/runtime_webshop_v2_confirm.yaml",
     __import__("os").environ.get("AUDIT_BANK_WS",
         "runs/e1_webshop_9b_trace_r11/evolve/champion.json")),
    ("alfworld", "configs/runtime_alfworld_v2_confirm.yaml",
     # §5.4-1 bank override: AUDIT_BANK_ALF lets us score the pre-decision
     # guidance bank vs the original veto-only champion.
     __import__("os").environ.get("AUDIT_BANK_ALF",
         "runs/e1_alfworld_9b_r5/evolve/champion.json")),
]

results = {}
SKIP_FILE = OUT_ROOT / "audit_summary.json"
_done = {}
if SKIP_FILE.is_file():
    try:
        _done = json.loads(SKIP_FILE.read_text())
    except Exception:
        _done = {}
_WS_OVERRIDE = bool(__import__("os").environ.get("AUDIT_BANK_WS"))
_ALF_OVERRIDE = bool(__import__("os").environ.get("AUDIT_BANK_ALF"))
_SKIP_DOMAINS = set((__import__("os").environ.get("AUDIT_SKIP_DOMAINS") or "").split(",")) - {""}
for domain, base_cfg, bank_ref in JOBS:
    if domain in _SKIP_DOMAINS:
        print(f"[skip-env] {domain} excluded by AUDIT_SKIP_DOMAINS")
        continue
    _bank_override = _ALF_OVERRIDE if domain == "alfworld" else _WS_OVERRIDE
    if _done.get(domain, {}).get("n_scored", 0) > 0 and not _bank_override:
        print(f"[skip] {domain} already audited ({_done[domain]['n_scored']} scored)")
        results[domain] = _done[domain]
        continue
    raw = yaml.safe_load(open(base_cfg))
    raw["policy"]["model_path"] = MODEL
    raw.setdefault("execution", {})["runs_root"] = "runs"
    raw["training"]["require_teacher_readiness"] = False  # audit is scoring-only
    raw["seed"] = 17
    tmp_cfg = OUT_ROOT / f"audit_cfg_{domain}.yaml"
    tmp_cfg.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    cfg = load_config(str(tmp_cfg))
    audit = run_teacher_signal_audit(
        domain=domain,
        cfg=cfg,
        bank_ref=bank_ref,
        out_path=OUT_ROOT / f"teacher_signal_audit_{domain}{'_guid' if ((domain == 'alfworld' and _ALF_OVERRIDE) or (domain == 'webshop' and _WS_OVERRIDE)) else ''}.json",
        n_tasks=64,
        max_decisions_per_episode=8,
        max_control_decisions=24,
        seed=17,
    )
    a = audit.to_json()
    results[domain] = a
    # §5.3/§11.4 admission checks (reported, not auto-fatal — the caller reads them)
    cov = a["teacher_valid_token_coverage"]
    dmean = a["delta_abs_mean"]
    ctrl = a["empty_bank_control_abs_mean"]
    print(f"[gate:{domain}] coverage={cov:.3f} delta_abs_mean={dmean:.4f} "
          f"control_abs={ctrl:.5f} changed_view={a['teacher_changed_view_rate']:.3f} "
          f"pos_frac={a['gap_positive_frac']:.3f} neg_frac={a['gap_negative_frac']:.3f}",
          flush=True)

import json
_merged = dict(_done)
_merged.update({k: v for k, v in results.items() if v})
(OUT_ROOT / "audit_summary.json").write_text(json.dumps(_merged, indent=2), "utf-8")
print("AUDIT DONE ->", OUT_ROOT / "audit_summary.json")
PYEOF
