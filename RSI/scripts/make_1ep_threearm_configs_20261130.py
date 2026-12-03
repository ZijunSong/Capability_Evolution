#!/usr/bin/env python3
"""Derive the 12 training configs for the ALFWorld 1-epoch three-arm x two-model
experiment (2026-11-30, user directive: HarnessOPD / Only-OPD / Only-RL at
1 epoch on 9B (8 GPUs) and 27B (16 GPUs)).

Bases (both PROVEN in this codebase):
  9B  <- configs/adv_pilot_20261122/alfworld_e2_a2_r1.yaml   (lr 5e-6, eprps 2,  8 ranks)
  27B <- configs/adv_pilot_20261122/alfworld_e2_27b_a2_r1.yaml (lr -> 2e-6 fix, eprps -> 1, 16 ranks)

Frozen design (docs/alfworld_1ep_threearm_twomodel_20261130.md):
  - 42 rollout batches == 1 epoch (664-task work_train pool, 16 episodes/batch).
    16 eps/batch is preserved on BOTH models: 9B 8 ranks x eprps 2, 27B 16 ranks
    x eprps 1 (matches the independently-derived webshop_27b 16rank recipe).
  - lambda = 0.01 (only positive dose in the fixed-code screen).
  - Only-OPD carries aux_skip_zero_outcome_batches=false: the skip predicate
    uses raw-reward variance (service.py:770) and would wrongly drop teacher
    rows on uniform-reward batches whose outcome advantage is zero BY MODE.
  - 27B lr = 2e-6 (r7 vcqij outcome-collapse engineering fix).
  - target_optimizer_steps == max_rollout_batches == 42 (formal) / 2 (smoke).
No new config keys are introduced -> no config.py registration needed.
"""
import sys
import yaml
from pathlib import Path

RSI = Path("/mnt/songzijun/Capability_Evolution/RSI")
OUT = RSI / "configs" / "adv_pilot_20261122"

BASE_9B = OUT / "alfworld_e2_a2_r1.yaml"
BASE_27B = OUT / "alfworld_e2_27b_a2_r1.yaml"

# arm -> (aux_weight, outcome_advantage, aux_skip_zero_outcome_batches)
ARMS = {
    "harnessopd": (0.01, "official", True),
    "onlyopd": (0.01, "zero", False),
    "onlyrl": (0.0, "official", True),
}

MODELS = {
    "9b": {
        "base": BASE_9B,
        "lr": 5.0e-06,
        "eprps": 2,
        "checkpoint_every": 5,
        "batches": 42,
    },
    "27b": {
        "base": BASE_27B,
        "lr": 2.0e-06,
        "eprps": 1,  # 16 ranks x 1 == 8 ranks x 2 == 16 episodes/batch
        "checkpoint_every": 10,
        "batches": 42,
    },
}


def derive(model: str, arm: str, mode: str) -> Path:
    m = MODELS[model]
    aux_w, outcome, aux_skip = ARMS[arm]
    suffix = "" if mode == "formal" else "_smoke"
    cid = f"harnessopd_adv_alfworld_1ep{model}_{arm}{suffix}_r1" if mode == "formal" else \
        f"harnessopd_adv_alfworld_1ep{model}_{arm}_smoke"
    batches = m["batches"] if mode == "formal" else 2

    cfg = yaml.safe_load(open(m["base"]))
    cfg["campaign_id"] = cid
    t = cfg["training"]
    t["learning_rate"] = m["lr"]
    t["episodes_per_rank_per_step"] = m["eprps"]
    t["checkpoint_every"] = m["checkpoint_every"]
    t["target_optimizer_steps"] = batches
    t["max_rollout_batches"] = batches
    t["aux_weight"] = aux_w
    t["outcome_advantage"] = outcome
    t["aux_skip_zero_outcome_batches"] = aux_skip
    # keep alpha_adv 0.05 (common constant across all three arms per the
    # frozen arm table) and actor_seed_namespace pair-seed-17 from the base.
    t["decision_dump_dir"] = f"/mnt/songzijun/Capability_Evolution/RSI/runs/{cid}/decisions"
    t["dump_rows_dir"] = f"/mnt/songzijun/Capability_Evolution/RSI/runs/{cid}/rows"

    out = OUT / f"alfworld_1ep{model}_{arm}{'' if mode == 'formal' else '_smoke'}.yaml"
    yaml.safe_dump(cfg, open(out, "w"), sort_keys=False, allow_unicode=True)
    return out


def assert_config(path: Path, model: str, arm: str, mode: str) -> None:
    cfg = yaml.safe_load(open(path))
    aux_w, outcome, aux_skip = ARMS[arm]
    m = MODELS[model]
    suffix = "" if mode == "formal" else "_smoke"
    cid = (f"harnessopd_adv_alfworld_1ep{model}_{arm}{suffix}_r1" if mode == "formal"
           else f"harnessopd_adv_alfworld_1ep{model}_{arm}_smoke")
    batches = m["batches"] if mode == "formal" else 2
    t = cfg["training"]
    checks = [
        ("campaign_id", cfg["campaign_id"], cid),
        ("training.method", t["method"], "harness_opd_adv_rl"),
        ("training.learning_rate", float(t["learning_rate"]), m["lr"]),
        ("training.episodes_per_rank_per_step", int(t["episodes_per_rank_per_step"]), m["eprps"]),
        ("training.target_optimizer_steps", int(t["target_optimizer_steps"]), batches),
        ("training.max_rollout_batches", int(t["max_rollout_batches"]), batches),
        ("training.aux_weight", float(t["aux_weight"]), aux_w),
        ("training.outcome_advantage", t["outcome_advantage"], outcome),
        ("training.aux_skip_zero_outcome_batches", bool(t["aux_skip_zero_outcome_batches"]), aux_skip),
        ("training.alpha_adv", float(t["alpha_adv"]), 0.05),
        ("training.actor_seed_namespace", t["actor_seed_namespace"], "pair-seed-17"),
        ("training.stop_after_zero_signal_batches", int(t["stop_after_zero_signal_batches"]), 3),
        ("training.skip_globally_zero_signal", bool(t["skip_globally_zero_signal"]), True),
        ("seed", cfg["seed"], 17),
        ("suite.manifest_is_authoritative", cfg["suite"]["manifest_is_authoritative"], True),
    ]
    for name, got, want in checks:
        assert got == want, f"{path.name}: {name} = {got!r} != {want!r}"
    for k in ("decision_dump_dir", "dump_rows_dir"):
        assert cid in t[k], f"{path.name}: {k} must contain {cid}: {t[k]}"
    assert t["decision_dump_dir"].endswith("/decisions")
    assert t["dump_rows_dir"].endswith("/rows")
    # cross-arm invariants
    assert t.get("aux_task_id_prefixes") is None, "M2 family gate must NOT leak into three-arm configs"
    print(f"  OK {path.name}: cid={cid} lr={m['lr']:.1e} eprps={m['eprps']} "
          f"batches={batches} aux_w={aux_w} outcome={outcome} aux_skip={aux_skip}")


def main() -> None:
    made = []
    for model in ("9b", "27b"):
        for arm in ("harnessopd", "onlyopd", "onlyrl"):
            for mode in ("formal", "smoke"):
                p = derive(model, arm, mode)
                assert_config(p, model, arm, mode)
                made.append(str(p.relative_to(RSI)))
    print(f"\n{len(made)} configs written + asserted:")
    for p in made:
        print(" ", p)


if __name__ == "__main__":
    sys.exit(main())
