"""E1 gradient probe (plan §5.2): measure ||λg_H|| / ||g_R|| and cosine on
FIXED replay batches to calibrate the aux weight λ.

For every dumped batch (A2 run's rows dump — pre-centering outcome + raw
rewards):

1. rebuild the batch exactly as the training loop would (centering, zero-
   outcome gate, global normalizers — single process, full batch);
2. g_R  = grads from ``backward_token_adv`` with aux_weight=0 (outcome only);
3. g_S  = grads with aux_weight=λ (g_R + λg_H — the merged single-backward
   form online training uses);
4. g_H  = (g_S − g_R) / λ, reported as λg_H = g_S − g_R;
5. ratio = ‖λg_H‖ / ‖g_R‖ (undefined states recorded, never divided blind),
   cosine(g_R, λg_H).

Scans several λ candidates and reports which lands in the plan's 5–10% band.
Runs on ONE gpu, single process — the 8-card E1 replay consistency itself
reuses the training entry (service replay_rows_glob), this probe is only the
λ calibration instrument.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402


def _flatten_grads(model) -> torch.Tensor:
    parts = [
        p.grad.detach().float().reshape(-1)
        for p in model.parameters()
        if p.grad is not None
    ]
    if not parts:
        return torch.zeros(1)
    return torch.cat(parts)


def _grad_norm(model) -> float:
    g = _flatten_grads(model)
    return float(g.norm().item())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-dir", required=True, help="dump_rows_dir of the A2 run")
    ap.add_argument("--config", required=True, help="training campaign yaml (model path, aux gate)")
    ap.add_argument("--out", required=True, help="output json path")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--lambdas", default="0.01,0.05,0.1,0.5")
    ap.add_argument("--max-batches", type=int, default=5)
    args = ap.parse_args()

    import yaml

    from rsi.config import load_config
    from rsi.opd.records import PolicyGradientRowV2
    from rsi.training.backend import GlobalNormalizers
    from rsi.training.hf_reference import HFReferenceBackend
    from rsi.training.lora import LoRAConfig, apply_lora
    from rsi.providers.factory import build_policy

    cfg = load_config(args.config)
    training_cfg = cfg.section("training")
    aux_skip_zero = bool(training_cfg.get("aux_skip_zero_outcome_batches", False))
    outcome_mode = str(training_cfg.get("outcome_advantage", "official"))
    ref_beta = float(training_cfg.get("reference_beta", 0.0))

    # ---- load dumped batches ------------------------------------------------
    files = sorted(glob.glob(str(Path(args.rows_dir) / "batch_*.json")))
    if not files:
        print(f"FATAL: no rows dumps under {args.rows_dir}", flush=True)
        return 1
    by_batch: dict[int, list[dict]] = {}
    for f in files:
        p = json.loads(Path(f).read_text(encoding="utf-8"))
        by_batch.setdefault(int(p["batch_index"]), []).append(p)
    batches = []
    for b in sorted(by_batch)[: max(1, args.max_batches)]:
        rows: list[PolicyGradientRowV2] = []
        rewards: list[float] = []
        for payload in sorted(by_batch[b], key=lambda p: int(p.get("rank", 0))):
            rows.extend(PolicyGradientRowV2.from_json(x) for x in payload.get("rows") or [])
            rewards.extend(float(x) for x in payload.get("episode_rewards") or ())
        batches.append({"batch_index": b, "rows": rows, "rewards": rewards})

    # ---- rebuild normalizers exactly as the distributed loop does ----------
    def build_norms(rewards: list[float], rows: list[PolicyGradientRowV2]) -> tuple[GlobalNormalizers, list[PolicyGradientRowV2], float]:
        n = len(rewards)
        mean_r = sum(rewards) / max(1, n)
        var_r = (
            sum((r - mean_r) ** 2 for r in rewards) / (n - 1)
            if n > 2
            else 0.0
        )
        centered = rows
        if outcome_mode == "official":
            from dataclasses import replace as _dc_replace

            centered = [_dc_replace(r, outcome_advantage=r.outcome_advantage - mean_r) for r in rows]
        elif outcome_mode == "zero":
            from dataclasses import replace as _dc_replace

            centered = [_dc_replace(r, outcome_advantage=0.0) for r in rows]
        aux_d = float(sum(1 for r in centered if r.has_valid_pair()))
        if aux_skip_zero and var_r < 1e-12 and n > 0:
            aux_d = 0.0
        norms = GlobalNormalizers(
            global_action_tokens=max(1, sum(len(r.action_token_ids) for r in centered)),
            global_opd_weight=0.0,
            world_size=1,
            global_abs_advantage_sum=sum(
                abs(float(r.outcome_advantage)) * sum(r.action_mask or ()) for r in centered
            ),
            global_aux_decisions=aux_d,
        )
        return norms, centered, var_r

    # ---- model + backend ----------------------------------------------------
    policy = build_policy(cfg, device=args.device)
    # mirror service._apply_lora_if_configured: seed IMMEDIATELY before
    # apply_lora (after build_policy consumed RNG) so the probe starts from
    # the identical adapter coordinates as the real training run.
    torch.manual_seed(int(cfg.seed) * 7919 + 13)
    lora_dict = dict(training_cfg.get("lora") or {})
    lora = LoRAConfig(
        rank=int(lora_dict.get("rank", 32)),
        alpha=float(lora_dict.get("alpha", 64)),
        target_suffixes=tuple(lora_dict.get("target_suffixes") or LoRAConfig().target_suffixes),
    )
    apply_lora(policy.model, lora)
    from rsi.training.lora import freeze_non_lora_, lora_init_digest

    freeze_non_lora_(policy.model)
    init_digest = lora_init_digest(policy.model)
    lambdas = [float(x) for x in args.lambdas.split(",")]
    lr = float(training_cfg.get("learning_rate", 5e-6))

    report: dict = {
        "rows_dir": args.rows_dir,
        "config_digest": cfg.digest(),
        "init_adapter_digest": init_digest,
        "reference_beta": ref_beta,
        "batches": [],
        "lambda_summary": {},
    }
    print(f"probe: {len(batches)} batches, lambdas={lambdas}", flush=True)

    for lam in lambdas:
        b_r = HFReferenceBackend(
            model=policy.model, lr=lr, aux_weight=0.0, reference_beta=ref_beta, device=args.device,
        )
        b_s = HFReferenceBackend(
            model=policy.model, lr=lr, aux_weight=lam, reference_beta=ref_beta, device=args.device,
        )
        per_batch = []
        for bt in batches:
            norms, centered, var_r = build_norms(bt["rewards"], bt["rows"])
            if norms.global_aux_decisions <= 0:
                per_batch.append({
                    "batch_index": bt["batch_index"],
                    "skipped": "zero_outcome_or_no_pairs",
                    "var_r": var_r,
                    "aux_decisions": float(norms.global_aux_decisions),
                })
                continue
            # g_R
            b_r.zero_grad()
            b_r.backward_token_adv(centered, norms)
            g_r = _flatten_grads(policy.model)
            norm_r = float(g_r.norm().item())
            # g_S (merged single backward, aux_weight=λ)
            b_s.zero_grad()
            rep_s = b_s.backward_token_adv(centered, norms)
            g_s = _flatten_grads(policy.model)
            norm_s = float(g_s.norm().item())
            lam_g_h = g_s - g_r  # the aux contribution λg_H (exact, linear in grads)
            norm_h = float(lam_g_h.norm().item())
            if norm_r > 0 and norm_h > 0:
                ratio = norm_h / norm_r
                cos = float(
                    torch.nn.functional.cosine_similarity(g_r, lam_g_h, dim=0).item()
                )
            else:
                ratio = None
                cos = None
            per_batch.append({
                "batch_index": bt["batch_index"],
                "n_rows": len(centered),
                "aux_decisions": float(norms.global_aux_decisions),
                "norm_g_r": norm_r,
                "norm_lambda_g_h": norm_h,
                "norm_merged": norm_s,
                "ratio": ratio,
                "cosine": cos,
                "aux_loss": rep_s.get("aux_loss"),
                "d_bank_abs_mean": rep_s.get("d_bank_abs_mean"),
                "d_base_abs_mean": rep_s.get("d_base_abs_mean"),
            })
            print(
                f"  λ={lam} batch={bt['batch_index']} ‖g_R‖={norm_r:.4e} "
                f"‖λg_H‖={norm_h:.4e} ratio={ratio if ratio is None else round(ratio, 4)} "
                f"cos={cos if cos is None else round(cos, 4)}",
                flush=True,
            )
        report["batches"].append({"lambda": lam, "per_batch": per_batch})
        valid = [p for p in per_batch if p.get("ratio") is not None]
        if valid:
            report["lambda_summary"][str(lam)] = {
                "ratio_mean": sum(p["ratio"] for p in valid) / len(valid),
                "cosine_mean": sum(p["cosine"] for p in valid) / len(valid),
                "n_batches": len(valid),
            }

    in_band = {
        lam: s
        for lam, s in report["lambda_summary"].items()
        if 0.05 <= s["ratio_mean"] <= 0.10
    }
    report["lambda_in_5_10pct_band"] = sorted(in_band)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"probe done -> {out}")
    print(f"λ in 5–10% band: {report['lambda_in_5_10pct_band'] or '(none — pick closest below 10%)'}")
    for lam, s in sorted(report["lambda_summary"].items()):
        print(f"  λ={lam}: ratio_mean={s['ratio_mean']:.4f} cosine_mean={s['cosine_mean']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
