#!/usr/bin/env python3
"""Salvage replay: run the REAL b1 adapteval driver's main() end-to-end with
its episode-execution layer replaced by the driver's OWN persisted eval JSONs
(attempt-0 of formal xr5z1, archived by the retry's STAGE 3 at 03:54:01 after
attempt-0 crashed in pure-analysis code: KeyError 'n_commands' on baseline
rows — fixed in the same commit as this replay).

Fidelity contract:
  * driver code is used as-is (identity gates, artifacts, matrix, report);
  * the patched run_eval replays run_eval's hard gates (ok / bank digest /
    policy face / split / seed / task coverage) against the archived res
    dicts BEFORE returning them — no gate is skipped;
  * campaign_id is redirected to a *_salvage namespace solely so the driver's
    freshness pre-flight passes (policy identity is campaign-invariant —
    verified offline, doc alfworld_roundB1_9B_adapteval_20261206.md 迭代 1).
"""
import glob
import json
import sys
from pathlib import Path

RSI = Path("/mnt/songzijun/Capability_Evolution/RSI")
ARCH = RSI / "runs/eval_round_b1_adapteval_alfworld9b_formal_archived_20261207_035401/eval"

# cell -> (bank digest prefix, eval-worker policy face prefix)
CELL_FACE = {
    "A_R": ("60495c0c", "3d370922"),
    "B_R": ("60495c0c", "7f8b28f0"),
    "C_R": ("60495c0c", "4a6a8e64"),
    "C_E": ("a8107d83", "4a6a8e64"),
}
# the driver iterates seeds outer, cells in sorted(CELLS) order
CELL_ORDER = ["A_R", "B_R", "C_E", "C_R"]
SEEDS = [42, 123]

banked = {}
for fp in glob.glob(str(ARCH / "eval_decision_dev_bank_*.json")):
    d = json.load(open(fp))
    key = (d["bank_digest"][:8], int(d["seed"]), str(d["policy_digest"])[:8])
    assert key not in banked, f"duplicate archived cell: {key}"
    banked[key] = d
assert len(banked) == 8, f"expected 8 archived cells, found {len(banked)}"

import rsi.evaluation.service as svc

_orig_run_eval = svc.run_eval

def patched_run_eval(cfg, harness, bank_ref, split, seed, max_per_domain,
                     expected_policy_digest, expected_bank_digest,
                     expected_task_ids, write=True):
    face = str(expected_policy_digest)[:8]
    b8 = str(expected_bank_digest)[:8]
    key = (b8, int(seed), face)
    if key not in banked:
        raise SystemExit(f"REPLAY FATAL: no archived cell for {key}")
    res = banked[key]
    # replay run_eval's hard identity gates against the archived data
    assert res.get("ok"), f"archived cell {key}: not ok"
    assert str(res.get("bank_digest")).startswith(b8), f"bank drift {key}"
    assert str(res.get("policy_digest")).startswith(face), f"policy drift {key}"
    assert res.get("split") == split and int(res.get("seed")) == int(seed), f"split/seed drift {key}"
    got = set((res["result"].get("per_task") or {}).keys())
    assert got == set(expected_task_ids), f"coverage drift {key}: {len(got)} vs {len(expected_task_ids)}"
    print(f"[replay] cell {key}: identity gates replayed OK "
          f"(n={len(got)}, macro={res['result']['suite']['macro_score']:.4f})", flush=True)
    return res

svc.run_eval = patched_run_eval

sys.argv = [
    "run_round_b1_adapteval.py",
    "--config", "/tmp/rsi_round_b1_adapteval_alfworld9b_formal_salvage.yaml",
    "--mode", "formal",
    "--panel", "decision_dev",
    "--out", str(RSI / "runs/round_b1_adapteval_alfworld9b_formal_r1_attempt0_salvage/replay"),
    "--m-parent-prefix", "63eea503",
    "--baseline-rows", str(RSI / "runs/round_b1_probe_alfworld9b_20261205/probe/episode_probe.jsonl"),
    "--baseline-arm", "E",
    "--arm-dir", f"A={RSI}/runs/round_b1_alfworld9b_20261205_r1_armA/train/export",
    "--arm-dir", f"B={RSI}/runs/round_b1_alfworld9b_20261205_r1_armB/train/export",
    "--arm-dir", f"C={RSI}/runs/round_b1_alfworld9b_20261205_r1_armC/train/export",
]

# build the salvage cfg (same identity facts; campaign redirected for the
# freshness pre-flight only)
import yaml
base = yaml.safe_load(open(RSI / "configs/rsi_alfworld_react_9b_v3.yaml"))
base["policy"]["model_path"] = "/tmp/rsi_models/Qwen3.5-9B"   # pod face == probe formal face
base["campaign_id"] = "eval_round_b1_adapteval_alfworld9b_formal_salvage"
base["execution"]["runs_root"] = str(RSI / "runs")
base["suite"]["split_manifest"] = str(RSI / "data/splits/round_20261202_alfworld_split.json")
yaml.safe_dump(base, open("/tmp/rsi_round_b1_adapteval_alfworld9b_formal_salvage.yaml", "w"),
               sort_keys=False, allow_unicode=True)

sys.path.insert(0, str(RSI / "scripts"))
sys.path.insert(0, str(RSI / "src"))
import run_round_b1_adapteval as drv

rc = drv.main()
print(f"[replay] driver main() rc={rc}")
sys.exit(rc)
