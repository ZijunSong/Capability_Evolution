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
from rsi.opd.advantage import (
    ZERO_SIGNAL_EPS,
    build_advantage,
    cispo_adv_loss,
    cispo_paired_aux_row_loss,
    cispo_sampled_teacher_gap_row_loss,
    extreme_log_ratio_fraction,
    paired_d_bank_vector,
    sampled_teacher_gap_vector,
)
from rsi.opd.losses import (
    DEFAULT_CLIP_HIGH,
    DEFAULT_CLIP_LOW,
    DEFAULT_OPD_GATE_BETA,
    cispo_token_loss,
    gated_projected_gap_loss,
)
from rsi.opd.records import OPDRow, PolicyGradientRowV2, RLRow, aux_row_family_allowed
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
    # P2 §5.2: λ of the paired bank term L_H (the OLD single-term
    # alpha_adv-folded advantage is retired for the two-term contract —
    # outcome term and bank term now have SEPARATE normalizations).
    aux_weight: float = 0.0
    # M2 (family-conditional aux λ): task-id prefixes whose rows receive the
    # bank term L_H (empty = uniform legacy behavior).  |D_H| normalization
    # is NOT changed — eligible rows keep the exact uniform-run weight.
    aux_task_id_prefixes: tuple[str, ...] = ()
    # Round-plan §5.2: capability-gated aux — when True, a row enters L_H only
    # when ``row.capability_applies == 1`` (the prefix gate g_i multiplies the
    # row numerator; |D_H| stays the pre-gate global paired count).  Rows with
    # capability_applies == -1 under a gated run are a CONTRACT FAILURE (the
    # WebShop missing-key class: a gated run must never silently fall back to
    # ungated behavior).
    aux_capability_gated: bool = False
    # Plan v2 §5.2 auxiliary mode: "paired_differential" (legacy, d_bank =
    # guided - plain) or "sampled_teacher_gap" (d_j = clip(lp_Tj - lp_ref)):
    # arm B consumes the plain/min-teacher score, arm C the guided/q-teacher
    # score; lp_ref = row.old_logprobs (raw full-vocab logits log_softmax,
    # same convention as the teacher scorer — verified 2026-12-05).
    auxiliary_mode: str = "paired_differential"
    # plan v2 §5.2 train arm routing — only meaningful (and only allowed) under
    # auxiliary_mode="sampled_teacher_gap": "A" = outcome-only (aux_weight 0),
    # "B" = min-teacher gap, "C" = q-teacher gap.
    train_arm: str = ""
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
        if self.auxiliary_mode not in ("paired_differential", "sampled_teacher_gap"):
            raise ProtocolViolation(
                f"unknown auxiliary_mode {self.auxiliary_mode!r} (expected "
                "'paired_differential' or 'sampled_teacher_gap' — plan v2 §5.2)"
            )
        if self.auxiliary_mode == "sampled_teacher_gap":
            if self.train_arm not in ("A", "B", "C"):
                raise ProtocolViolation(
                    f"auxiliary_mode=sampled_teacher_gap requires train_arm 'A'|'B'|'C' "
                    f"(A = outcome-only, B = min-teacher gap, C = q-teacher gap), "
                    f"got {self.train_arm!r}"
                )
            if self.train_arm == "A" and self.aux_weight != 0.0:
                raise ProtocolViolation(
                    "train_arm='A' is outcome-only (plan v2 §5.2): aux_weight must be "
                    "0.0, got {self.aux_weight!r}"
                )
        elif self.train_arm:
            raise ProtocolViolation(
                f"train_arm={self.train_arm!r} is only meaningful under "
                "auxiliary_mode=sampled_teacher_gap — refusing a silently "
                "miscombined config (plan v2 §5.2)"
            )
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
        """Two-term signed-advantage backward (P2 §5.2; one step).

        Per row, ONE merged backward of L = L_R + λ·L_H (both terms read
        ``new_lp`` from the SAME activation graph, so a second separate
        ``.backward()`` would hit the freed graph — r1 smoke pytest gate):
        gradients are additive, the merged backward equals the two-pass sum.

        - ``L_R``: outcome-only CISPO — per-token advantage = the centered
          episode outcome, global effective-token denominator.  Math identical
          to ``rl_only``; the teacher gap is NOT folded in (the old
          alpha_adv-broadcast form conflated the bank effect with the
          frozen-base/numerics difference and mis-normalized both).
        - ``L_H``: paired bank-correction term — d_bank = guided - plain from
          the frozen teacher pair (§3.3), per-decision mean, GLOBAL paired
          decision count |D_H| denominator, stop-gradient CISPO ratio weight.
          Rows without a valid pair contribute ZERO aux gradient (legacy rows
          replay the outcome term unchanged).

        Per-row backward keeps one activation graph resident (r3 OOM
        postmortem); the advantage vectors are built under no_grad; only
        ``new_lp`` carries gradient (§12.1 stop-gradient contract).
        """
        if not rows:
            return {"token_adv_loss": 0.0, "n_token_adv_rows": 0.0}
        # Release the rollout/collector phase's cached blocks before the first
        # backward: the fla gated_delta_rule backward AUTOTUNES on its first
        # call per shape bucket (benchmarks many workspace configs while this
        # row's forward graph is resident) and the transient spike OOM'd the
        # jbbr9 smoke at step 1 (qk2il playbook: empty_cache before big allocs).
        torch.cuda.empty_cache()
        Z = float(normalizers.global_action_tokens)
        aux_D = float(getattr(normalizers, "global_aux_decisions", 0.0) or 0.0)
        loss_sum = 0.0
        aux_loss_sum = 0.0
        n_tokens = 0
        n_aux_rows = 0
        n_aux_trigger = 0
        n_aux_family_blocked = 0
        n_aux_gate_blocked = 0
        db_trig_abs_sum = 0.0
        db_trig_n = 0
        pos_adv = 0.0
        neg_adv = 0.0
        clip_frac_sum = 0.0
        extreme_frac_sum = 0.0
        d_bank_abs_sum = 0.0
        d_bank_n = 0
        d_base_abs_sum = 0.0
        # plan v2 §5.2 sampled-mode diagnostics: lp_Tq - lp_Tmin on the common
        # valid slots (raw + nonzero-row count) — logged for BOTH arms.
        q_gap_raw_sum = 0.0
        q_gap_n = 0
        q_gap_nonzero_rows = 0
        for row in rows:
            row.validate()
            new_lp = self._token_logprobs(row.prompt_token_ids, row.action_token_ids)
            old_lp = torch.tensor(row.old_logprobs, dtype=torch.float32, device=self.device)
            mask = torch.tensor(row.action_mask, dtype=torch.float32, device=self.device)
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
            # L_R: outcome-only (alpha forced 0 — the bank term is L_H below)
            n_action = len(row.action_token_ids)
            zero_teacher = torch.zeros(1, n_action, device=self.device)
            total_adv, learning_adv, raw_gap = build_advantage(
                old_lp.unsqueeze(0),
                zero_teacher,
                torch.zeros(1, n_action, device=self.device),
                torch.zeros(1, 1, device=self.device),
                outcome,
                ref_lp,
                alpha=0.0,
                beta=self.reference_beta,
                gap_clip=self.gap_clip,
                center=self.advantage_center,
                whiten=self.advantage_whiten,
                opd_normalize=self.opd_normalize,
            )
            loss_tok = cispo_adv_loss(new_lp.unsqueeze(0), old_lp.unsqueeze(0), total_adv, mask.unsqueeze(0), Z)
            # L_H: the paired bank term (rows without a valid pair: zero aux).
            # Built BEFORE backward — it reuses new_lp's graph — then ONE
            # merged backward per row (see docstring).
            d_bank: torch.Tensor | None = None
            plain: torch.Tensor | None = None
            pm: torch.Tensor | None = None
            loss_aux: torch.Tensor | None = None
            _family_ok = aux_row_family_allowed(row.task_group_id, self.aux_task_id_prefixes)
            # Round-plan §5.2: the prefix gate g_i enters the LOSS-ELIGIBILITY
            # decision before any backward.  Under a gated run a paired row
            # without explicit 0/1 applicability is a contract failure (the
            # WebShop missing-key class — never silently treat as ungated).
            _cap_gate: float = 1.0
            if self.aux_capability_gated:
                if row.capability_applies not in (0, 1):
                    raise ProtocolViolation(
                        f"row {row.row_id}: aux_capability_gated=True but "
                        f"capability_applies={row.capability_applies!r} (must be 0/1) — "
                        "the collector failed to record capability gating; refusing to "
                        "train with an unknown-scope teacher signal"
                    )
                _cap_gate = float(row.capability_applies)
            elif row.capability_applies not in (-1, 0, 1):
                raise ProtocolViolation(
                    f"row {row.row_id}: capability_applies={row.capability_applies!r} "
                    "is outside the -1/0/1 contract"
                )
            if (
                self.aux_weight > 0.0
                and aux_D > 0.0
                and row.has_valid_pair()
                and _family_ok
                and _cap_gate == 1.0
            ):
                guided = torch.tensor(row.teacher_logprobs_on_student, dtype=torch.float32, device=self.device)
                plain = torch.tensor(row.teacher_plain_logprobs, dtype=torch.float32, device=self.device)
                pm = torch.tensor(
                    [
                        1 if (g and p) else 0
                        for g, p in zip(row.teacher_valid_mask, row.teacher_plain_valid_mask)
                    ],
                    dtype=torch.float32,
                    device=self.device,
                )
                d_bank = paired_d_bank_vector(guided, plain, pm, gap_clip=self.gap_clip)
                if self.auxiliary_mode == "sampled_teacher_gap":
                    # plan v2 §5.2: arm B consumes the MIN (plain) teacher
                    # score, arm C the Q (guided) teacher score — each against
                    # the rollout actor's own frozen score logprob (lp_ref =
                    # old_lp, verified same scoring convention).  d_bank here is
                    # the generic per-token gap vector slot.
                    _teacher_j = plain if self.train_arm == "B" else guided
                    d_bank = sampled_teacher_gap_vector(_teacher_j, old_lp, pm, gap_clip=self.gap_clip)
                    loss_aux = cispo_sampled_teacher_gap_row_loss(
                        new_lp,
                        old_lp,
                        d_bank,
                        mask,
                        pm,
                        aux_decisions_global=aux_D,
                        aux_weight=self.aux_weight,
                        clip_low=self.clip_low,
                        clip_high=self.clip_high,
                        capability_gate=_cap_gate,
                    )
                else:
                    loss_aux = cispo_paired_aux_row_loss(
                        new_lp,
                        old_lp,
                        d_bank,
                        mask,
                        aux_decisions_global=aux_D,
                        aux_weight=self.aux_weight,
                        clip_low=self.clip_low,
                        clip_high=self.clip_high,
                        capability_gate=_cap_gate,
                    )
            elif (
                self.aux_weight > 0.0
                and aux_D > 0.0
                and row.has_valid_pair()
                and _family_ok
                and _cap_gate == 0.0
            ):
                # valid pair, capability not triggered: the row still counts in
                # |D_H| (denominator computed pre-gate) but contributes ZERO
                # aux gradient — the g_i numerator gate (round-plan §5.2).
                n_aux_gate_blocked += 1
            elif (
                self.aux_weight > 0.0
                and aux_D > 0.0
                and row.has_valid_pair()
                and not _family_ok
            ):
                n_aux_family_blocked += 1
            total_loss = loss_tok if loss_aux is None else loss_tok + loss_aux
            # Per-row headroom: the previous rows' freed graphs stay as
            # reserved-unallocated; releasing them before THIS row's backward
            # maximizes room for the fla autotune transient (jbbr9 OOM site).
            torch.cuda.empty_cache()
            total_loss.backward()
            loss_sum += float(loss_tok.detach().item())
            n_tokens += int(mask.sum().item())
            if loss_aux is not None:
                aux_loss_sum += float(loss_aux.detach().item())
                n_aux_rows += 1
                if self.aux_capability_gated:
                    n_aux_trigger += 1
                with torch.no_grad():
                    pm_bool = pm > 0
                    if pm_bool.any():
                        d_bank_abs_sum += float(d_bank[pm_bool].abs().mean().item())
                        d_bank_n += 1
                        d_base_abs_sum += float((plain[pm_bool] - old_lp.detach()[pm_bool]).abs().mean().item())
                        if self.aux_capability_gated:
                            db_trig_abs_sum += float(d_bank[pm_bool].abs().mean().item())
                            db_trig_n += 1
                        if self.auxiliary_mode == "sampled_teacher_gap":
                            _qgap = guided[pm_bool] - plain[pm_bool]
                            q_gap_raw_sum += float(_qgap.mean().item())
                            q_gap_n += 1
                            if bool((_qgap.abs() > 1e-8).any().item()):
                                q_gap_nonzero_rows += 1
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
                        _db_stats = (
                            {
                                "d_bank_mean": float(d_bank[pm > 0].mean().item()),
                                "d_bank_min": float(d_bank[pm > 0].min().item()),
                                "d_bank_max": float(d_bank[pm > 0].max().item()),
                                "d_base_abs_mean": float((plain[pm > 0] - old_lp.detach()[pm > 0]).abs().mean().item()),
                            }
                            if d_bank is not None and pm is not None and bool((pm > 0).any())
                            else {"d_bank_mean": 0.0, "d_bank_min": 0.0, "d_bank_max": 0.0, "d_base_abs_mean": 0.0}
                        )
                        with open(_p, "a") as _f:
                            _f.write(_json.dumps({
                                "row_id": row.row_id,
                                "episode_id": row.episode_id,
                                "decision_index": row.decision_index,
                                "task_group_id": row.task_group_id,
                                "outcome_advantage": row.outcome_advantage,
                                "teacher_confidence": row.teacher_confidence,
                                "teacher_status": row.teacher_status,
                                "n_action_tokens": int(mask.sum().item()),
                                **_db_stats,
                                "learning_adv_mean": float(_v.mean().item()) if _v.numel() else 0.0,
                                "learning_adv_min": float(_v.min().item()) if _v.numel() else 0.0,
                                "learning_adv_max": float(_v.max().item()) if _v.numel() else 0.0,
                                "opd_normalize": self.opd_normalize,
                                "aux_weight": self.aux_weight,
                                "aux_family_allowed": aux_row_family_allowed(
                                    row.task_group_id, self.aux_task_id_prefixes
                                ),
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
            "aux_loss": aux_loss_sum,
            # round-plan §5.2 funnel: n_aux_rows_used counts rows that passed
            # the actual loss-eligibility gate (aux_weight>0, aux_D>0, valid
            # pair, family allowed, g_i==1) and entered the merged backward.
            "n_aux_rows": float(n_aux_rows),
            "n_aux_rows_trigger": float(n_aux_trigger),
            "n_aux_gate_blocked": float(n_aux_gate_blocked),
            "n_aux_family_blocked": float(n_aux_family_blocked),
            "aux_entered_backward": float(n_aux_rows > 0),
            "d_bank_abs_mean": (d_bank_abs_sum / d_bank_n) if d_bank_n else 0.0,
            "d_bank_abs_mean_trigger": (db_trig_abs_sum / db_trig_n) if db_trig_n else 0.0,
            "d_base_abs_mean": (d_base_abs_sum / d_bank_n) if d_bank_n else 0.0,
            # plan v2 §5.2 sampled-mode additions
            "aux_uses_min_teacher": (float(self.train_arm == "B") if self.auxiliary_mode == "sampled_teacher_gap" else 0.0),
            "q_gap_raw_mean": (q_gap_raw_sum / q_gap_n) if q_gap_n else 0.0,
            "n_nonzero_q_gap_rows": float(q_gap_nonzero_rows),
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
