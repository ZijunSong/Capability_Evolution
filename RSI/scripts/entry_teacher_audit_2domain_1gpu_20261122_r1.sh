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

# ---------------------------------------------------------------- dep preflight
# The 3050749 image's default python may lack torch/transformers on a fresh
# import chain — the working train entries always run this preflight first.
python - <<'PY'
import importlib, subprocess, sys
need = []
for mod, pkg in (("yaml", "pyyaml"), ("numpy", "numpy"), ("torch", "torch"),
                 ("transformers", "transformers")):
    try:
        importlib.import_module(mod)
    except ImportError:
        need.append(pkg)
if need:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "-i", "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple", *need])
for pkg, mod in (("flash-linear-attention", "flash_linear_attention"), ("causal-conv1d", "causal_conv1d")):
    try:
        importlib.import_module(mod)
    except ImportError:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
            "-i", "https://pkgs.d.xiaomi.net/artifactory/api/pypi/pypi-virtual/simple", pkg])
        print(("installed" if r.returncode == 0 else "MISSING (fallback kernel):"), pkg)
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "devices", torch.cuda.device_count() if torch.cuda.is_available() else 0)
print("transformers", transformers.__version__)
PY

if [ ! -f "$MODEL_LOCAL/config.json" ]; then
  rm -rf "$MODEL_LOCAL"; mkdir -p "$MODEL_LOCAL"
  cp -r "$MODEL_SRC/." "$MODEL_LOCAL/"
fi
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
     "runs/e1_webshop_9b_trace_r11/evolve/champion.json"),
    ("alfworld", "configs/runtime_alfworld_v2_confirm.yaml",
     # readiness-bound champion (digest c31e0e88 == alfworld_confirm_r1 readiness)
     "runs/e1_alfworld_9b_r5/evolve/champion.json"),
]

results = {}
for domain, base_cfg, bank_ref in JOBS:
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
        out_path=OUT_ROOT / f"teacher_signal_audit_{domain}.json",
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
(OUT_ROOT / "audit_summary.json").write_text(json.dumps(results, indent=2), "utf-8")
print("AUDIT DONE ->", OUT_ROOT / "audit_summary.json")
PYEOF
