"""OPD-as-advantage math (guide §4.2/§4.3/§6.2).

Signed advantage construction + the CISPO-with-signed-advantage objective:

- ``build_advantage``: A_total = A_env + alpha * clip(teacher_lp - old_lp)
  + beta * clip(ref_lp - old_lp), with teacher-invalid slots masked to zero
  contribution (never a fake zero logprob).
- ``cispo_adv_loss``: the SAME CISPO core as ``opd.losses.cispo_token_loss``
  (ratio clamp detached, stop-grad advantage) but taking a per-token
  advantage vector, so negative gaps DECREASE the sampled token's
  probability and positive gaps increase it — the property the legacy
  gated-gap loss provably lacks (guide §3: ∂L/∂ℓS ≤ 0 always).

Theoretical scope (§4.2): at old=new, un-clipped, fully-masked teacher
coverage, the expected policy gradient of the signed gap term matches a local
reverse-KL descent direction on the sampled token; clipping/action filtering/
future-state drift make this an approximation, NOT a global trust region.
``test_local_reverse_kl_gradient`` pins the un-clipped equivalence.
"""

from __future__ import annotations

import torch

from rsi.contracts.errors import ProtocolViolation

DEFAULT_GAP_CLIP = 2.0
DEFAULT_ALPHA_ADV = 0.05
DEFAULT_REFERENCE_BETA = 0.01
# guide §7.2: near-zero threshold for "the batch carries no signal" — floats,
# so only numerical dust, never a real signal, is treated as zero.
ZERO_SIGNAL_EPS = 1e-8


@torch.no_grad()
def build_advantage(
    old_lp: torch.Tensor,
    teacher_lp: torch.Tensor,
    teacher_mask: torch.Tensor,
    confidence: torch.Tensor,
    outcome_adv: torch.Tensor,
    ref_lp: torch.Tensor | None,
    *,
    alpha: float = DEFAULT_ALPHA_ADV,
    beta: float = DEFAULT_REFERENCE_BETA,
    gap_clip: float = DEFAULT_GAP_CLIP,
    center: bool = False,
    whiten: bool = False,
    opd_normalize: str = "token_sum",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token total advantage from signed gaps.

    Shapes: old/teacher/mask/ref ``[B, T]``; confidence/outcome_adv ``[B, 1]``
    (broadcast over tokens).  Returns ``(total_adv, learning_adv, raw_gap)`` —
    the learning tensor excludes the reference pullback so the global
    no-signal gate ignores pure-reference batches (guide §6.2).

    ``center``/``whiten`` stay False by default (§4.2: do not normalize away
    the sign or inflate numerical dust); the flags exist only for the
    declared ablations.
    """
    if not (old_lp.shape == teacher_lp.shape == teacher_mask.shape):
        raise ProtocolViolation(
            f"advantage shape mismatch: old={tuple(old_lp.shape)} teacher={tuple(teacher_lp.shape)} "
            f"mask={tuple(teacher_mask.shape)}"
        )
    if not torch.isfinite(old_lp).all():
        raise ProtocolViolation("non-finite behavior logprobs in build_advantage")
    valid = teacher_mask.bool()
    if valid.any() and not torch.isfinite(teacher_lp[valid]).all():
        raise ProtocolViolation("non-finite teacher logprobs in VALID slots (guide §6.1)")
    # invalid teacher slots take the old value so gap=0 there (NaN * 0 unsafe)
    safe_teacher = torch.where(valid, teacher_lp.float(), old_lp.float())
    raw_gap = safe_teacher - old_lp.float()
    opd_raw = raw_gap.clamp(-float(gap_clip), float(gap_clip)) * valid.float() * confidence.float()
    opd = opd_raw
    if opd_normalize == "action_mean":
        # collapse postmortem: token_sum lets a 100-token action accumulate
        # alpha*(-clip)*T ≈ -10, swamping the ±0.25 outcome term and pushing
        # EVERY sampled token down (webshop/alfworld T2+T3 all collapsed at
        # step 4).  action_mean replaces the per-token OPD vector by
        # alpha*mean(valid gap) spread uniformly over the action's tokens, so
        # the per-ACTION OPD total is alpha*mean(gap) — comparable to the
        # outcome term regardless of action length (guide §4.3 per-decision
        # normalization ablation, promoted after the T2/T3 collapse).
        n_tok = valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        opd_scalar = opd_raw.sum(dim=1, keepdim=True) / n_tok  # = mean(valid clamped gap)
        # spread the MEAN over the action's tokens so Σ_tokens opd == scalar
        # (per-action OPD total = alpha*mean(gap), independent of length)
        opd = (opd_scalar / n_tok).expand(-1, opd_raw.shape[1]) * valid.float()
    elif opd_normalize != "token_sum":
        raise ProtocolViolation(f"unknown opd_normalize {opd_normalize!r}")
    if beta:
        if ref_lp is None:
            raise ProtocolViolation("reference_beta > 0 requires reference logprobs on every row")
        if not torch.isfinite(ref_lp).all():
            raise ProtocolViolation("non-finite reference logprobs (guide §6.1: block the batch)")
        ref = (ref_lp.float() - old_lp.float()).clamp(-float(gap_clip), float(gap_clip))
    else:
        ref = torch.zeros_like(old_lp)
    learning_adv = outcome_adv.float() + float(alpha) * opd
    if center:
        learning_adv = learning_adv - learning_adv.mean()
    if whiten and float(learning_adv.std()) > 1e-8:
        learning_adv = (learning_adv - learning_adv.mean()) / learning_adv.std()
    total_adv = (learning_adv + float(beta) * ref).detach()
    return total_adv, learning_adv.detach(), raw_gap.detach()


def cispo_adv_loss(
    new_lp: torch.Tensor,
    old_lp: torch.Tensor,
    total_adv: torch.Tensor,
    action_mask: torch.Tensor,
    global_action_tokens: float,
    *,
    clip_low: float = 0.8,
    clip_high: float = 1.2,
) -> torch.Tensor:
    """CISPO token objective with per-token advantage (§4.3).

    ``-Σ mask · sg[clamp(exp(new-old), lo, hi)] · sg[A] · new_lp / Z``.

    ``global_action_tokens`` is the GLOBAL effective-token denominator (all
    ranks, SUM-reduced once per batch) — never re-normalized per rank.  A
    non-positive denominator is a caller bug: the no-signal gate must have
    skipped the batch before any backward.
    """
    if global_action_tokens <= 0:
        raise ProtocolViolation(
            "cispo_adv_loss called with global_action_tokens<=0 — the global "
            "no-signal gate must skip empty batches before backward (§7.2)"
        )
    new = new_lp.float()
    old = old_lp.detach().float()
    mask = action_mask.float()
    log_ratio = new - old
    # extreme ratios are recorded by the caller via extreme_log_ratio_fraction;
    # clamping bounds the surrogate without hiding the count.
    ratio_weight = log_ratio.clamp(-20.0, 20.0).exp().clamp(float(clip_low), float(clip_high)).detach()
    adv = total_adv.detach().float()
    per_tok = -(ratio_weight * adv * new * mask)
    return per_tok.sum() / float(global_action_tokens)


def extreme_log_ratio_fraction(new_lp: torch.Tensor, old_lp: torch.Tensor, *, limit: float = 20.0) -> float:
    """Fraction of masked tokens whose |log-ratio| exceeds ``limit`` (§6.2)."""
    with torch.no_grad():
        lr = (new_lp.float() - old_lp.detach().float()).abs()
        return float((lr > float(limit)).float().mean().item()) if lr.numel() else 0.0
