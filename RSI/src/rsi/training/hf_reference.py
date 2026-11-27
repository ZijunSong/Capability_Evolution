"""HF reference training backend (single process, small models, CPU/GPU).

Real gradients through a real causal LM.  Semantics (task book §9.1):

- CISPO rows: ``weight = stopgrad(clamp(exp(new_lp - old_lp), lo, hi))``,
  token term ``-weight * adv * new_lp * mask``, reduced by the global
  effective-action-token normalizer.
- OPD rows: gated projected-gap
  ``L = sum(w m g (sg[lT] - lS)) / sum(w m)`` with Teacher/gate stop-grad,
  scaled by ``lambda_opd``.  Weighted-sum + world-size scaling form lives in
  ``opd.losses.scale_projected_gap_loss`` for distributed backends.

The objective is explicitly the gated gap — never silently a PPO surrogate or
GRPO default.  ``test_loss_and_grad_parity`` pins the numerics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from rsi.contracts.errors import NotImplementedCapability, ProtocolViolation
from rsi.opd.advantage import ZERO_SIGNAL_EPS, build_advantage, cispo_adv_loss, extreme_log_ratio_fraction
from rsi.opd.losses import (
    DEFAULT_CLIP_HIGH,
    DEFAULT_CLIP_LOW,
    DEFAULT_OPD_GATE_BETA,
    cispo_token_loss,
    gated_projected_gap_loss,
)
from rsi.opd.records import OPDRow, PolicyGradientRowV2, RLRow
from rsi.training.backend import GlobalNormalizers


@dataclass
class HFReferenceBackend:
    model: Any
    lambda_opd: float = 0.01
    gate_beta: float = DEFAULT_OPD_GATE_BETA
    gate_mode: str = "sigmoid"
    clip_low: float = DEFAULT_CLIP_LOW
    clip_high: float = DEFAULT_CLIP_HIGH
    lr: float = 1e-4
    max_grad_norm: float = 1.0
    # guide §9.1: explicit weight_decay (AdamW default 0.01 was an UNDECLARED
    # regularizer in every previous run).
    weight_decay: float = 0.0
    name: str = "hf_reference"
    consumes_opd: bool = True
    # guide §6.3: capability flag for the OPD-as-advantage channel.
    consumes_token_advantage: bool = True
    # harness_opd_adv_rl hyper-parameters (§9.1 conservative starts)
    alpha_adv: float = 0.05
    reference_beta: float = 0.01
    gap_clip: float = 2.0
    advantage_center: bool = False
    advantage_whiten: bool = False
    # Collapse postmortem (webshop/alfworld T2+T3 all collapsed at step 4):
    # the OPD term summed over 30-100 action tokens reaches alpha*(-2)*T
    # ≈ -3..-10, swamping the ±0.25 outcome term — every sampled token's
    # probability got pushed down → distribution collapse.  "action_mean"
    # divides the OPD term by the per-row valid-token count, making the OPD
    # contribution per ACTION comparable to the outcome term regardless of
    # action length (guide §4.3 "每个 decision 归一" ablation, promoted from
    # optional to the diagnostic default).
    opd_normalize: str = "token_sum"  # token_sum | action_mean
    # per-decision diagnostics dump dir (guide §10 per_decision_jsonl); empty
    # = off.  Written by backward_token_adv: row id + gap stats + advantage
    # split — the data the collapse attribution lacked.
    decision_dump_dir: str = ""
    device: str = "cpu"
    # PR-09 (guide §8.4): the ORIGINAL policy/tokenizer identity.  export_policy()
    # previously constructed HFPolicy(self.model) without a tokenizer, which
    # silently fell back to the ByteTokenizer — the exported policy encoded
    # prompts with a different vocabulary than the policy being trained.
    source_policy: Any = field(default=None, repr=False)
    _optimizer: Any = field(default=None, repr=False)
    step_count: int = 0
    # distributed hook called right before optimizer.step() (grad all_reduce)
    grad_sync_hook: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        from rsi.providers.tiny_hf import tune_torch_threads

        tune_torch_threads()
        import os

        if self.device == "cpu" and torch.cuda.is_available():
            # default to GPU when available; multi-GPU layouts pin via env
            self.device = os.environ.get("RSI_TRAIN_DEVICE", "cuda")
        self.model.to(self.device)
        # LoRA / partial training: optimize only requires_grad params (full
        # params when nothing is frozen — e.g. the tiny reference model).
        trainable = [p for p in self.model.parameters() if p.requires_grad] or list(
            self.model.parameters()
        )
        # guide §7.2/§9.1: weight_decay is EXPLICIT (0.0 default), never the
        # implicit AdamW 0.01 that silently shaped earlier runs.
        self._optimizer = torch.optim.AdamW(trainable, lr=self.lr, weight_decay=float(self.weight_decay))
        self.n_trainable_params = sum(p.numel() for p in trainable)

    # -- logprob helper ----------------------------------------------------
    def _token_logprobs(self, prompt_ids: Sequence[int], target_ids: Sequence[int]) -> torch.Tensor:
        """Differentiable logprobs of ``target_ids`` given ``prompt_ids``."""
        if len(target_ids) == 0:
            return torch.zeros(0, device=self.device, requires_grad=True)
        full = torch.tensor([list(prompt_ids) + list(target_ids)], dtype=torch.long, device=self.device)
        out = self.model(full)
        logp = torch.log_softmax(out.logits[0].float(), dim=-1)
        offset = len(prompt_ids)
        gathered = []
        for i, tid in enumerate(target_ids):
            pos = offset + i - 1
            if pos < 0:
                gathered.append(torch.zeros((), device=self.device))
            else:
                gathered.append(logp[pos, tid])
        return torch.stack(gathered)

    def forward_logprobs(self, prompt_ids: Sequence[int], target_ids: Sequence[int]) -> list[float]:
        self.model.eval()
        with torch.no_grad():
            return [float(x) for x in self._token_logprobs(prompt_ids, target_ids).tolist()]

    # -- TrainingBackend ---------------------------------------------------
    def zero_grad(self) -> None:
        self.model.train()
        self._optimizer.zero_grad(set_to_none=True)

    def backward_rl(self, rows: Sequence[RLRow], normalizers: GlobalNormalizers) -> dict[str, float]:
        if not rows:
            return {"rl_loss": 0.0, "n_rl_rows": 0.0}
        # r3 OOM postmortem: accumulating loss GRAPHS for every row and calling
        # backward() once retained all rows' activation graphs simultaneously —
        # a 9B model on one 80G card cannot hold ~150 decisions' graphs. Backward
        # PER ROW instead (gradients are additive: identical total gradient,
        # one graph resident at a time). Loss value accumulated under no_grad.
        loss_sum = 0.0
        clip_hits = 0
        tokens = 0
        for row in rows:
            new_lp = self._token_logprobs(row.prompt_token_ids, row.action_token_ids)
            old_lp = torch.tensor(row.old_logprobs, dtype=torch.float32, device=self.device)
            mask = torch.tensor(row.action_mask, dtype=torch.float32, device=self.device)
            loss_tok = cispo_token_loss(
                new_lp,
                old_lp,
                row.advantage,
                mask,
                clip_low=self.clip_low,
                clip_high=self.clip_high,
                normalizer=float(normalizers.global_action_tokens),
            )
            loss_tok.backward()
            loss_sum += float(loss_tok.detach().item())
            with torch.no_grad():
                ratio = (new_lp.detach() - old_lp).exp()
                clipped = ratio.clamp(min=self.clip_low, max=self.clip_high)
                clip_hits += int((ratio != clipped).sum().item())
                tokens += int(mask.sum().item())
        return {
            "rl_loss": loss_sum,
            "n_rl_rows": float(len(rows)),
            "ratio_clip_fraction": clip_hits / max(1, tokens),
        }

    def backward_token_adv(self, rows: Sequence[PolicyGradientRowV2], normalizers: GlobalNormalizers) -> dict[str, float]:
        """Signed-advantage CISPO backward (guide §4.3, one loss, one step).

        Per-row backward keeps one activation graph resident (r3 OOM
        postmortem); gradients are additive so the total matches the batched
        loss.  The advantage vector is built under no_grad; only ``new_lp``
        carries gradient (§12.1 stop-gradient contract).
        """
        if not rows:
            return {"token_adv_loss": 0.0, "n_token_adv_rows": 0.0}
        Z = float(normalizers.global_action_tokens)
        loss_sum = 0.0
        n_tokens = 0
        pos_adv = 0.0
        neg_adv = 0.0
        clip_frac_sum = 0.0
        extreme_frac_sum = 0.0
        for row in rows:
            row.validate()
            new_lp = self._token_logprobs(row.prompt_token_ids, row.action_token_ids)
            old_lp = torch.tensor(row.old_logprobs, dtype=torch.float32, device=self.device)
            mask = torch.tensor(row.action_mask, dtype=torch.float32, device=self.device)
            teacher_lp = torch.tensor(
                row.teacher_logprobs_on_student or row.old_logprobs,
                dtype=torch.float32, device=self.device,
            ).unsqueeze(0)
            teacher_mask = torch.tensor(
                row.teacher_valid_mask or tuple(0 for _ in row.action_token_ids),
                dtype=torch.float32, device=self.device,
            ).unsqueeze(0)
            conf = torch.tensor([[float(row.teacher_confidence)]], device=self.device)
            outcome = torch.tensor([[float(row.outcome_advantage)]], device=self.device)
            ref_lp = (
                torch.tensor(row.reference_logprobs, dtype=torch.float32, device=self.device).unsqueeze(0)
                if row.reference_logprobs
                else None
            )
            if self.reference_beta and ref_lp is None:
                raise ProtocolViolation(
                    f"row {row.row_id}: reference_beta>0 but reference logprobs missing — "
                    "block the batch (guide §6.1), never fabricate scores"
                )
            total_adv, learning_adv, raw_gap = build_advantage(
                old_lp.unsqueeze(0),
                teacher_lp,
                teacher_mask,
                conf,
                outcome,
                ref_lp,
                alpha=self.alpha_adv,
                beta=self.reference_beta,
                gap_clip=self.gap_clip,
                center=self.advantage_center,
                whiten=self.advantage_whiten,
                opd_normalize=self.opd_normalize,
            )
            loss_tok = cispo_adv_loss(new_lp.unsqueeze(0), old_lp.unsqueeze(0), total_adv, mask.unsqueeze(0), Z)
            loss_tok.backward()
            loss_sum += float(loss_tok.detach().item())
            n_tokens += int(mask.sum().item())
            with torch.no_grad():
                vals = learning_adv[0]
                pos_adv += float(vals[vals > 0].sum().item())
                neg_adv += float(vals[vals < 0].sum().item())
                ratio = (new_lp.detach() - old_lp).exp()
                clip_frac_sum += float(
                    ((ratio < self.clip_low) | (ratio > self.clip_high)).float().mean().item()
                )
                extreme_frac_sum += extreme_log_ratio_fraction(new_lp.unsqueeze(0), old_lp.unsqueeze(0))
                # per-decision diagnostics (guide §10; the collapse attribution
                # had no row-level data).  One JSONL line per decision:
                # gap stats + advantage split + identity.
                if self.decision_dump_dir:
                    try:
                        import json as _json
                        import os as _os
                        import time as _time

                        _os.makedirs(self.decision_dump_dir, exist_ok=True)
                        _p = _os.path.join(
                            self.decision_dump_dir,
                            f"decisions_r{_os.environ.get('RANK', '0')}_{_time.strftime('%m%d')}.jsonl",
                        )
                        _v = vals[mask[0] > 0]
                        with open(_p, "a") as _f:
                            _f.write(_json.dumps({
                                "row_id": row.row_id,
                                "episode_id": row.episode_id,
                                "decision_index": row.decision_index,
                                "task_group_id": row.task_group_id,
                                "outcome_advantage": row.outcome_advantage,
                                "teacher_confidence": row.teacher_confidence,
                                "n_action_tokens": int(mask.sum().item()),
                                "gap_mean": float(raw_gap[0][teacher_mask[0] > 0].mean().item()) if teacher_mask[0].any() else 0.0,
                                "gap_min": float(raw_gap[0][teacher_mask[0] > 0].min().item()) if teacher_mask[0].any() else 0.0,
                                "gap_max": float(raw_gap[0][teacher_mask[0] > 0].max().item()) if teacher_mask[0].any() else 0.0,
                                "learning_adv_mean": float(_v.mean().item()) if _v.numel() else 0.0,
                                "learning_adv_min": float(_v.min().item()) if _v.numel() else 0.0,
                                "learning_adv_max": float(_v.max().item()) if _v.numel() else 0.0,
                                "opd_normalize": self.opd_normalize,
                                "alpha_adv": self.alpha_adv,
                            }) + "\n")
                    except Exception:  # noqa: BLE001 - diagnostics never kill training
                        pass
        return {
            "token_adv_loss": loss_sum,
            "n_token_adv_rows": float(len(rows)),
            "n_token_adv_tokens": float(n_tokens),
            "adv_positive_sum": pos_adv,
            "adv_negative_sum": neg_adv,
            "ratio_clip_fraction_mean": clip_frac_sum / max(1, len(rows)),
            "extreme_log_ratio_fraction": extreme_frac_sum / max(1, len(rows)),
        }

    def backward_opd(
        self, rows: Sequence[OPDRow], normalizers: GlobalNormalizers, *, lambda_opd: float | None = None
    ) -> dict[str, float]:
        from rsi.opd.losses import gated_action_gap_weighted_sum, scale_projected_gap_loss

        lam = self.lambda_opd if lambda_opd is None else float(lambda_opd)
        if not rows:
            return {"opd_loss": 0.0, "n_opd_rows": 0.0}
        # r3 OOM postmortem: same per-row backward as backward_rl — gradients
        # accumulate additively; one graph resident at a time.
        loss_sum = 0.0
        n_tokens = 0
        for row in rows:
            if not row.target_token_ids:
                continue
            student_lp = self._token_logprobs(row.student_prompt_token_ids, row.target_token_ids)
            teacher_lp = torch.tensor(row.teacher_logprobs, dtype=torch.float32, device=self.device)
            mask = torch.tensor(row.target_mask, dtype=torch.float32, device=self.device)
            weight = torch.tensor(
                row.token_weight or [1.0] * len(row.target_token_ids),
                dtype=torch.float32,
                device=self.device,
            )
            # §9.1 global-weight form: Σ w m g (sg[lT] − lS) / Σ_global w m.
            # Manual SUM grad all-reduce across ranks (world_size=1 scaling here)
            # then yields the exact full-batch OPD gradient.
            numer = gated_action_gap_weighted_sum(
                student_lp,
                teacher_lp,
                weight * mask,
                gate_beta=self.gate_beta,
                gate_mode=self.gate_mode,
            )
            loss_row = scale_projected_gap_loss(
                numer,
                lambda_opd=lam,
                z_gap=normalizers.global_opd_weight,
                world_size=1,
            )
            loss_row.backward()
            loss_sum += float(loss_row.detach().item())
            n_tokens += int(mask.sum().item())
        if n_tokens == 0:
            return {"opd_loss": 0.0, "n_opd_rows": float(len(rows)), "skipped_no_tokens": 1.0}
        grad_norm = self._grad_norm()
        return {
            "opd_loss": loss_sum,
            "n_opd_rows": float(len(rows)),
            "n_opd_tokens": float(n_tokens),
            "opd_grad_norm": grad_norm,
        }

    def _grad_norm(self) -> float:
        total = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().float().norm(2).item() ** 2)
        return total ** 0.5

    def optimizer_step(self, *, skip_if_zero_grad: bool = True) -> dict[str, float]:
        if self.grad_sync_hook is not None:
            self.grad_sync_hook()  # e.g. all_reduce(SUM) across ranks
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        # guide §7.2: after a uniform SUM sync the gradient can still be
        # EXACTLY zero (signals cancel); stepping then only applies stale
        # momentum/decay.  Skip is recorded, not hidden.
        if skip_if_zero_grad:
            has_grad = False
            for p in trainable:
                if p.grad is not None and float(p.grad.abs().sum().item()) > ZERO_SIGNAL_EPS:
                    has_grad = True
                    break
            if not has_grad:
                return {"grad_norm": 0.0, "optimizer_steps": float(self.step_count), "skipped_zero_grad": 1.0}
        norm = torch.nn.utils.clip_grad_norm_(trainable, self.max_grad_norm)
        self._optimizer.step()
        self.step_count += 1
        return {"grad_norm": float(norm), "optimizer_steps": float(self.step_count)}

    def export_policy(self) -> Any:
        from rsi.providers.tiny_hf import HFPolicy

        # PR-09 (guide §8.4): preserve the source policy's real tokenizer and
        # chat-template identity.  A tokenizer-less HFPolicy(model) call falls
        # back to ByteTokenizer, so the exported artifact decoded ids from a
        # different vocabulary than the policy that produced them.
        if self.source_policy is not None and getattr(self.source_policy, "tokenizer", None) is not None:
            policy = HFPolicy(
                self.model,
                base_model_id=f"hf_reference-step{self.step_count}",
                device=self.device,
            )
            # graft the REAL tokenizer onto the exported policy wrapper
            policy.tokenizer = self.source_policy.tokenizer
            policy.tokenizer_digest = self.source_policy.tokenizer_digest
            policy.chat_template_digest = self.source_policy.chat_template_digest
        else:
            policy = HFPolicy(self.model, base_model_id=f"hf_reference-step{self.step_count}", device=self.device)
        policy.policy_artifact = policy.policy_artifact.__class__.make(
            policy.policy_artifact.base_model_id,
            kind="trained",
            parent_policy_id=policy.policy_artifact.policy_id,
            extra={
                "steps": self.step_count,
                "tokenizer_digest": getattr(policy, "tokenizer_digest", ""),
            },
        )
        return policy
