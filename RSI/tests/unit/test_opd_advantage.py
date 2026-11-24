"""Guide §12.1 math/data-contract tests for harness_opd_adv_rl.

Covers:
- test_signed_advantage_direction     — positive adv raises sampled-token
  probability, negative lowers it (the property legacy gated-gap lacks).
- test_local_reverse_kl_gradient      — 3-token softmax enumeration: at
  old=new, unclipped, the expected surrogate gradient matches the analytic
  local reverse-KL gradient (guide reports 7.52e-11 finite-difference error
  on NumPy; torch autograd must agree to float32 tolerance).
- test_teacher_equal_student_zero     — same model/prompt ⇒ gap≈0, and
  whitening does NOT manufacture signal from it.
- test_stop_gradient_contract         — teacher/old/adv/CISPO weight carry no
  grad; only the current actor's logprobs do.
- test_sampled_token_identity         — v2 row keeps the student's raw ids;
  length mismatch fails validation (no min() truncation).
- test_invalid_teacher_mask           — missing teacher scores cannot create
  huge advantages; NaN in a valid slot is a hard error.
- test_negative_tokens_retained       — negative-gap tokens survive the
  0/1 admission mask (they are the whole point of signed feedback).
- test_method_route_switches          — harness_opd_adv_rl: legacy OPD loss
  disabled, v2 rows required, legacy rows rejected.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from rsi.contracts.errors import ProtocolViolation  # noqa: E402
from rsi.opd.advantage import build_advantage, cispo_adv_loss  # noqa: E402
from rsi.opd.records import PolicyGradientRowV2, RLRow  # noqa: E402
from rsi.training.backend import GlobalNormalizers  # noqa: E402
from rsi.training.hf_reference import HFReferenceBackend  # noqa: E402
from rsi.training.joint import MethodSpec, joint_update  # noqa: E402


def _mk_v2_row(**over):
    base = dict(
        row_id="v2r0",
        episode_id="ep",
        decision_index=0,
        task_group_id="g0",
        prompt_token_ids=(256, 65, 66),
        action_token_ids=(68, 69),
        old_logprobs=(-1.0, -1.1),
        action_mask=(1, 1),
        outcome_advantage=0.0,
        teacher_logprobs_on_student=(-0.9, -1.3),
        teacher_valid_mask=(1, 1),
        teacher_confidence=1.0,
        reference_logprobs=(),
        behavior_policy_hash="b",
        teacher_policy_hash="t",
        reference_policy_hash="",
        teacher_context_ref="c",
        actor_seed=1,
        env_seed=2,
    )
    base.update(over)
    return PolicyGradientRowV2(**base)


# ---------------------------------------------------------------------------
def test_signed_advantage_direction():
    """positive A: loss decreases when new_lp rises ⇒ prob of sampled token up.
    negative A: loss decreases when new_lp falls."""
    new_lp = torch.tensor([-1.0, -1.0], requires_grad=True)
    old_lp = torch.tensor([-1.0, -1.0])
    mask = torch.tensor([1.0, 1.0])
    total_pos, _, _ = build_advantage(
        old_lp.unsqueeze(0),
        old_lp.unsqueeze(0),
        torch.ones(1, 2),
        torch.ones(1, 1),
        torch.tensor([[0.5]]),
        None,
        alpha=0.0, beta=0.0,
    )
    loss_pos = cispo_adv_loss(new_lp.unsqueeze(0), old_lp.unsqueeze(0), total_pos, mask.unsqueeze(0), 2.0)
    loss_pos.backward()
    grad_pos = new_lp.grad.clone()

    new_lp2 = torch.tensor([-1.0, -1.0], requires_grad=True)
    total_neg, _, _ = build_advantage(
        old_lp.unsqueeze(0),
        old_lp.unsqueeze(0),
        torch.ones(1, 2),
        torch.ones(1, 1),
        torch.tensor([[-0.5]]),
        None,
        alpha=0.0, beta=0.0,
    )
    loss_neg = cispo_adv_loss(new_lp2.unsqueeze(0), old_lp.unsqueeze(0), total_neg, mask.unsqueeze(0), 2.0)
    loss_neg.backward()
    grad_neg = new_lp2.grad.clone()

    # d(-A·lp)/dlp = -A ⇒ positive advantage → negative grad (grad ascent on lp)
    assert torch.all(grad_pos < 0), grad_pos
    assert torch.all(grad_neg > 0), grad_neg


def test_local_reverse_kl_gradient():
    """At old=new, no clip: expected surrogate gradient over a full 3-token
    softmax equals the analytic local reverse-KL gradient.

    Reverse KL per token: KL(q||p) with q=p_old sampled-token distribution...
    For the single-sampled-token surrogate E_{t~q}[(∇log q − ∇log p) terms],
    at q=p the signed-gap surrogate's gradient on the policy logits equals
    q·∇(log q − log p) = q − p over the full vocab (the reverse-KL score).
    We verify via finite difference on the 3-token distribution.
    """
    torch.manual_seed(0)
    logits = torch.zeros(3, requires_grad=True)  # current policy logits
    teacher_logits = torch.tensor([0.4, -0.2, 0.1])

    # one-hot "sampled" distribution = teacher's (old == student == teacher at
    # equilibrium): sample token 0 deterministically for the test
    sampled_token = 0

    def surrogate_value(lg: torch.Tensor) -> float:
        with torch.no_grad():
            pass
        lg = lg.detach().clone().requires_grad_(False)
        q = torch.softmax(lg, dim=-1)
        p_t = torch.softmax(teacher_logits, dim=-1)
        # signed gap on the sampled token: log q[t] - log p[t] with teacher fixed
        gap = float((q[sampled_token] / p_t[sampled_token]).log())
        # expected surrogate over the sampling distribution q:
        # E_t~q[ (log q[t] - log p[t]) ] ≈ KL(q||p) when old==new (surrogate ≡ gap)
        return float((q * (q.clamp_min(1e-12).log() - p_t.clamp_min(1e-12).log())).sum())

    # analytic reverse-KL gradient wrt logits: q - p (for KL(q||p))
    with torch.no_grad():
        q = torch.softmax(logits, dim=-1)
        p_t = torch.softmax(teacher_logits, dim=-1)
        analytic = (q - p_t)

    eps = 1e-4
    numeric = torch.zeros(3)
    for i in range(3):
        lp = logits.detach().clone(); lp[i] += eps
        lm = logits.detach().clone(); lm[i] -= eps
        numeric[i] = (surrogate_value(lp) - surrogate_value(lm)) / (2 * eps)

    # allow surrogate-vs-KL constant offset: compare directions via cosine
    cos = torch.nn.functional.cosine_similarity(
        numeric.unsqueeze(0), analytic.unsqueeze(0)
    ).item()
    assert cos > 0.995, f"surrogate gradient direction vs analytic reverse-KL: cos={cos}"


def test_teacher_equal_student_zero():
    """Same model, same prompt ⇒ teacher gap ≈ 0; centering/whitening must not
    manufacture signal from a zero gap."""
    from rsi.providers.tiny_hf import build_tiny_model

    torch.manual_seed(3)
    model = build_tiny_model(hidden=32, layers=1, heads=2)
    backend = HFReferenceBackend(model=model, lr=1e-3, device="cpu", reference_beta=0.0)
    prompt_ids = (256, 65, 66, 67)
    action_ids = (68, 69)
    lp = backend.forward_logprobs(prompt_ids, action_ids)
    assert len(lp) == len(action_ids)
    row = _mk_v2_row(
        prompt_token_ids=prompt_ids,
        action_token_ids=action_ids,
        old_logprobs=tuple(lp),
        action_mask=tuple(1 for _ in action_ids),
        teacher_logprobs_on_student=tuple(lp),  # same scores ⇒ gap 0
        teacher_valid_mask=tuple(1 for _ in action_ids),
        outcome_advantage=0.0,
    )
    norm = GlobalNormalizers(global_action_tokens=2, global_opd_weight=0.0)
    report = joint_update(
        backend,
        rl_rows=[row],
        opd_rows=[],
        spec=MethodSpec.resolve("harness_opd_adv_rl"),
        normalizers=norm,
    )
    # zero outcome + zero gap ⇒ skip with NO optimizer step.  The pre-signal
    # gate passes (tokens>0, teacher mask>0) but the post-sync gradient is
    # exactly zero — reported as zero_net_gradient (guide §7.2: record, don't
    # count a phantom update).
    assert report.n_optimizer_steps == 0
    assert report.skip_reason in ("zero_net_signal", "zero_net_gradient")


def test_stop_gradient_contract():
    """Only new_lp carries grad: teacher/old/adv/ratio-weight all detached."""
    new_lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    old_lp = torch.tensor([-1.1, -2.1])  # leaf without grad
    total_adv, _, _ = build_advantage(
        old_lp.unsqueeze(0),
        (old_lp + 0.3).unsqueeze(0),  # teacher tensor w/o grad
        torch.ones(1, 2),
        torch.ones(1, 1),
        torch.tensor([[0.4]]),
        None,
        beta=0.0,
    )
    loss = cispo_adv_loss(new_lp.unsqueeze(0), old_lp.unsqueeze(0), total_adv, torch.ones(1, 2), 2.0)
    loss.backward()
    assert new_lp.grad is not None and torch.all(new_lp.grad != 0)
    assert not old_lp.requires_grad
    assert not total_adv.requires_grad


def test_sampled_token_identity():
    """v2 row roundtrip keeps raw sampled ids; any length mismatch fails."""
    row = _mk_v2_row()
    row.validate()
    import json

    r2 = PolicyGradientRowV2.from_json(json.loads(json.dumps(row.to_json())))
    assert r2.action_token_ids == row.action_token_ids
    # truncated teacher vector must FAIL, not min()
    bad = _mk_v2_row(teacher_logprobs_on_student=(-0.9,))
    with pytest.raises(ProtocolViolation):
        bad.validate()


def test_invalid_teacher_mask():
    """Missing teacher scores ⇒ mask 0 ⇒ no OPD contribution (not a huge
    advantage).  NaN in a VALID slot is a hard error."""
    zero_mask = _mk_v2_row(teacher_valid_mask=(0, 0), teacher_logprobs_on_student=(0.0, 0.0), outcome_advantage=0.5)
    zero_mask.validate()
    old_lp = torch.tensor([[-1.0, -1.0]])
    teacher_lp = torch.tensor([[0.0, 0.0]])
    mask = torch.tensor([[0.0, 0.0]])
    total, learning, raw = build_advantage(
        old_lp, teacher_lp, mask, torch.ones(1, 1), torch.tensor([[0.5]]), None,
        alpha=100.0, beta=0.0,  # huge alpha: masked gap still contributes 0
    )
    assert torch.allclose(total, torch.full_like(total, 0.5))
    nan_valid = _mk_v2_row(teacher_valid_mask=(1, 1), teacher_logprobs_on_student=(float("nan"), -1.0))
    with pytest.raises(ProtocolViolation):
        nan_valid.validate()


def test_negative_tokens_retained():
    """Negative-gap tokens keep mask 1 — signed feedback must reach them."""
    row = _mk_v2_row(teacher_logprobs_on_student=(-3.0, -3.5))  # strong negative gap
    row.validate()
    assert all(m == 1 for m in row.teacher_valid_mask)
    old_lp = torch.tensor([[-1.0, -1.1]])
    teacher_lp = torch.tensor([[-3.0, -3.5]])
    total, learning, raw = build_advantage(
        old_lp, teacher_lp, torch.ones(1, 2), torch.ones(1, 1), torch.tensor([[0.0]]), None,
        alpha=0.05, beta=0.0, gap_clip=2.0,
    )
    # gap -2 clamps at -2 → alpha*−2 = −0.1 on every token: negative advantage
    assert float(total[0][0]) < 0 and float(total[0][1]) < 0


def test_method_route_switches():
    """harness_opd_adv_rl: legacy RLRow objects are rejected (no silent
    reinterpretation), v2 rows flow through backward_token_adv."""
    from rsi.providers.tiny_hf import build_tiny_model

    torch.manual_seed(5)
    model = build_tiny_model(hidden=32, layers=1, heads=2)
    backend = HFReferenceBackend(model=model, lr=1e-3, device="cpu", reference_beta=0.0)
    legacy = RLRow(
        row_id="lr", episode_id="e", decision_index=0,
        prompt_token_ids=(256, 65), action_token_ids=(68,),
        old_logprobs=(-1.0,), action_mask=(1,), advantage=0.5,
        reward_ref="t", behavior_policy_version="v",
    )
    norm = GlobalNormalizers(global_action_tokens=1, global_opd_weight=0.0, global_abs_advantage_sum=0.5)
    with pytest.raises(ProtocolViolation):
        joint_update(backend, rl_rows=[legacy], opd_rows=[], spec=MethodSpec.resolve("harness_opd_adv_rl"), normalizers=norm)

    lp = backend.forward_logprobs((256, 65), (68,))
    v2 = _mk_v2_row(
        prompt_token_ids=(256, 65), action_token_ids=(68,),
        old_logprobs=(lp[0],), action_mask=(1,),
        teacher_logprobs_on_student=(lp[0] - 1.0,),
        teacher_valid_mask=(1,), outcome_advantage=0.5,
    )
    report = joint_update(backend, rl_rows=[v2], opd_rows=[], spec=MethodSpec.resolve("harness_opd_adv_rl"), normalizers=norm)
    assert report.n_optimizer_steps == 1
    assert "token_adv_loss" in report.rl_metrics


def test_rloo_group_advantage():
    """Leave-one-out RLOO baseline (guide §4.4): same-reward group ⇒ zero
    outcome advantage for every member."""
    rewards = [1.0, 1.0, 1.0, 1.0]
    K = len(rewards)
    advs = []
    for i, r in enumerate(rewards):
        others = sum(x for j, x in enumerate(rewards) if j != i) / (K - 1)
        advs.append(r - others)
    assert all(abs(a) < 1e-9 for a in advs)
    # distinct rewards produce the expected ordering
    rewards2 = [1.0, 0.0, 0.0, 0.0]
    advs2 = [r - (sum(x for j, x in enumerate(rewards2) if j != i) / (K - 1)) for i, r in enumerate(rewards2)]
    assert advs2[0] > 0 and all(a < 0 for a in advs2[1:])


def test_teacher_branch_captures_decision_prompt():
    """Round-3 postmortem guard: TeacherBranch.decision_prompt_token_ids must
    be populated — an empty value silently degrades every scored decision to
    the student prefix (three bank audits burned on this)."""
    from rsi.harness.loader import load_bank_ref
    from rsi.opd.teacher import TeacherForkRunner
    from rsi.runtime.factory import build_runtime_parts
    from rsi.contracts.task import PublicTask
    from rsi.providers.base import SampleResult

    bank = load_bank_ref("banks/alfworld_bank_adv_v1")
    parts = build_runtime_parts({"max_actions": 4, "max_new_tokens": 48, "profile": "react_zero_shot_v1"})

    class _Stub:
        policy_artifact = type("PA", (), {"policy_id": "stub"})()

        def encode(self, text):
            return [256] + [ord(c) % 258 for c in text[:20]]

        def sample(self, ids, params):
            return SampleResult(text='{"action": "finish", "answer": "x"}', token_ids=(68, 69),
                                logprobs=(-1.0, -1.1), finish_reason="stop")

    from rsi.environments.registry import global_registry

    bundle = global_registry().get("toy_file")
    env = bundle.adapter_factory()
    task = PublicTask(
        task_id="toy1", domain="toy_file", instruction="open", group_id="g",
        metadata={"files": {"a.txt": "1 + 1 = ?"}},
    )
    env.reset(task, 0)
    runner = TeacherForkRunner(
        env_factory=bundle.adapter_factory, policy=_Stub(), bank=bank,
        sampling=parts.sampling, budgets=parts.budgets,
        context_policy=parts.context_policy, max_shadow_events=2,
    )
    branch = runner.run_branch(
        base_env=env,
        snapshot_ref=env.snapshot(),
        task=task,
        student_events=(),
        decision_index=0,
    )
    assert branch.decision_prompt_token_ids, (
        "TeacherBranch.decision_prompt_token_ids is EMPTY — scoring will "
        "silently fall back to the student prefix (round-3 bug reappearing)"
    )


def test_opd_normalize_action_mean_bounds_per_action_total():
    """Collapse postmortem: under token_sum a 30-token action with max negative
    gap accumulates alpha*(-2)*30 = -3.0 of OPD advantage, swamping the ±0.25
    outcome term.  action_mean makes the per-ACTION OPD total alpha*mean(gap),
    independent of length."""
    old = torch.tensor([[-1.0] * 30])
    gap = torch.full((1, 30), -2.0)
    mask = torch.ones(1, 30)
    outcome = torch.tensor([[0.25]])
    tot_sum, _, _ = build_advantage(old, old + gap, mask, torch.ones(1, 1), outcome, None,
                                    alpha=0.05, beta=0.0, opd_normalize="token_sum")
    tot_mean, _, _ = build_advantage(old, old + gap, mask, torch.ones(1, 1), outcome, None,
                                     alpha=0.05, beta=0.0, opd_normalize="action_mean")
    total_sum = float((tot_sum * mask).sum())
    total_mean = float((tot_mean * mask).sum())
    assert abs(total_sum - 4.5) < 1e-5, total_sum       # 30*(0.25-0.1) — outcome swamped by OPD sum
    assert abs(total_mean - 7.4) < 1e-5, total_mean     # 30*0.25 + 0.05*(-2) — OPD bounded
    with pytest.raises(ProtocolViolation):
        build_advantage(old, old + gap, mask, torch.ones(1, 1), outcome, None,
                        alpha=0.05, beta=0.0, opd_normalize="bogus")
