"""Guide §12.2 distributed/recovery tests — THROUGH the real entry points.

The 2026-11-22 audit's most serious defects lived BETWEEN
``run_train → collect → joint_update → optimizer_step``, so these tests do not
mock helpers: they drive ``joint_update``/checkpoint/broadcast over a real
2-process gloo group (tiny model, CPU).

Covered here:
- test_joint_two_rank_one_empty      — rank0 has rows, rank1 empty: no
  deadlock, identical params (the P0 empty-rank early-return bug).
- test_initial_lora_broadcast        — deliberately different rank seeds for
  LoRA A; broadcast makes them bit-identical and stay consistent.
- test_resume_all_ranks_equivalence  — 4 steps vs 2+save+resume+2 produce the
  same adapter content digests (all-rank restore, strict identity).
- test_global_metrics_rank0_zero     — rank0 reward 0 / rank1 reward 1: global
  mean is 0.5 (the rank0-only-log bug).

NOTE: worker functions live at MODULE TOP LEVEL — spawn cannot pickle
closures defined inside test bodies.
"""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.integration


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_two(fn, extra_args: tuple = ()) -> dict:
    """Spawn fn(0, port, q, *extra) and fn(1, port, q, *extra); collect results.

    Workers wrap themselves so an in-child exception travels back through the
    queue as {"rank": ..., "error": traceback} instead of leaving the parent
    waiting on a dead child (the child's stderr is swallowed by spawn+pytest).
    """
    import multiprocessing as mp

    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_guard, args=(fn, rank, port, q) + tuple(extra_args)) for rank in (0, 1)]
    for p in procs:
        p.start()
    results = {}
    for _ in range(2):
        item = q.get(timeout=240)
        if item.get("error"):
            raise RuntimeError(f"rank {item['rank']} worker failed:\n{item['error']}")
        results[item["rank"]] = item
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"rank exited with {p.exitcode}"
    return results


def _guard(fn, rank, port, out_q, *extra):
    """Top-level wrapper: run ``fn`` and forward exceptions through the queue."""
    try:
        fn(rank, port, out_q, *extra)
    except BaseException:  # noqa: BLE001 - report, then re-raise for exitcode
        import traceback

        out_q.put({"rank": rank, "error": traceback.format_exc()})
        raise


def _env(rank: int, port: int) -> None:
    os.environ.update(
        RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
    )


# ---------------------------------------------------------------------------
# workers (top-level for spawn pickling)


def _worker_one_empty(rank, port, out_q):
    """rank0 has RL rows with nonzero advantage; rank1 has NOTHING.

    Both ranks run joint_update + the grad-sync hook.  The pre-fix code
    early-returned on the empty rank, skipping the all_reduce → deadlock;
    the fixed code enters the same collectives with zero-filled grads.
    """
    _env(rank, port)
    from rsi.providers.tiny_hf import build_tiny_model
    from rsi.opd.records import RLRow
    from rsi.training.backend import GlobalNormalizers
    from rsi.training.distributed import all_reduce_grads, init_from_env, verify_rank_consistency
    from rsi.training.hf_reference import HFReferenceBackend
    from rsi.training.joint import MethodSpec, joint_update

    info = init_from_env()
    torch.manual_seed(100 + rank)
    model = build_tiny_model(hidden=32, layers=1, heads=2)
    backend = HFReferenceBackend(model=model, lr=1e-2, device="cpu")
    backend.grad_sync_hook = lambda: all_reduce_grads(model, info)
    rows: list = []
    if rank == 0:
        rows = [
            RLRow(
                row_id=f"r{i}", episode_id="e", decision_index=i,
                prompt_token_ids=(1, 2), action_token_ids=(3, 4),
                old_logprobs=(-0.5, -0.5), action_mask=(1, 1),
                advantage=0.5, reward_ref="t", behavior_policy_version="v0",
            )
            for i in range(2)
        ]
    # all-reduced global signal, exactly what service.py passes on real runs
    norm = GlobalNormalizers(global_action_tokens=8, global_opd_weight=0.0, world_size=1, global_abs_advantage_sum=4.0)
    report = joint_update(backend, rl_rows=rows, opd_rows=[], spec=MethodSpec.resolve("rl_only"), normalizers=norm)
    verify_rank_consistency(model, backend._optimizer, global_optimizer_step=1, dist_info=info)
    digest = float(sum(p.detach().abs().sum().item() for p in model.parameters()))
    out_q.put({"rank": rank, "steps": report.n_optimizer_steps, "skip": report.skip_reason, "digest": digest})


def _worker_lora_broadcast(rank, port, out_q, mode):
    _env(rank, port)
    from rsi.training.distributed import broadcast_trainable_parameters, init_from_env, verify_rank_consistency
    from rsi.training.lora import LoRAConfig, apply_lora, freeze_non_lora_, lora_state_dict

    info = init_from_env()
    # deliberately DIFFERENT seeds per rank — the old code trusted the seed
    torch.manual_seed(1000 + rank * 777)
    # a module tree with a q_proj Linear so apply_lora matches the default
    # target suffixes
    class _TinyAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(6, 6)

        def forward(self, x):
            return self.q_proj(x)

    model = _TinyAttn()
    cfg = LoRAConfig(rank=2, alpha=4.0)
    replaced = apply_lora(model, cfg)
    assert replaced, "apply_lora must wrap the q_proj module"
    freeze_non_lora_(model)
    pre_a = next(iter(lora_state_dict(model).values())).clone()
    if mode == "broadcast":
        broadcast_trainable_parameters(model, info)
        verify_rank_consistency(model, dist_info=info)
    post = lora_state_dict(model)
    out_q.put(
        {
            "rank": rank,
            "a_changed": not torch.equal(pre_a, next(iter(post.values()))),
            "a_sum": float(sum(float(v.abs().sum()) for k, v in post.items() if k.endswith(".lora_A"))),
        }
    )


def _train_two_steps(backend, info, rank: int, n: int = 2) -> None:
    from rsi.opd.records import RLRow
    from rsi.training.backend import GlobalNormalizers
    from rsi.training.joint import MethodSpec, joint_update

    rows = (
        [
            RLRow(
                row_id=f"r{i}", episode_id="e", decision_index=i,
                prompt_token_ids=(1, 2), action_token_ids=(3, 4),
                old_logprobs=(-0.5, -0.5), action_mask=(1, 1),
                advantage=0.4 + 0.1 * i, reward_ref="t", behavior_policy_version="v0",
            )
            for i in range(2)
        ]
        if rank == 0
        else []
    )
    # all-reduced global signal (4 steps of 4.0 — same as service.py contract)
    norm = GlobalNormalizers(global_action_tokens=8, global_opd_weight=0.0, world_size=1, global_abs_advantage_sum=4.0)
    for _ in range(n):
        joint_update(backend, rl_rows=rows, opd_rows=[], spec=MethodSpec.resolve("rl_only"), normalizers=norm)


def _worker_resume(rank, port, out_q, run_dir_str, phase):
    _env(rank, port)
    from rsi.training.backend import GlobalNormalizers  # noqa: F401
    from rsi.training.checkpoint import CheckpointIdentity, load_checkpoint, save_checkpoint
    from rsi.training.distributed import all_reduce_grads, broadcast_object, init_from_env, verify_rank_consistency
    from rsi.training.hf_reference import HFReferenceBackend
    from rsi.training.lora import adapter_digest, lora_state_dict

    info = init_from_env()
    torch.manual_seed(42)  # SAME seed: params agree even without broadcast
    from rsi.providers.tiny_hf import build_tiny_model
    model = build_tiny_model(hidden=32, layers=1, heads=2)
    backend = HFReferenceBackend(model=model, lr=1e-2, device="cpu")
    backend.grad_sync_hook = lambda: all_reduce_grads(model, info)
    run_dir = Path(run_dir_str)
    plan = {"dir": str(run_dir)} if phase == "resume" and rank == 0 else None
    plan = broadcast_object(plan, info)
    if phase == "resume":
        load_checkpoint(Path(plan["dir"]), backend=backend, restore_optimizer=True)
        verify_rank_consistency(model, backend._optimizer, global_optimizer_step=2, dist_info=info)
    _train_two_steps(backend, info, rank, n=2)
    digest = adapter_digest(lora_state_dict(model))
    if phase == "save" and rank == 0:
        save_checkpoint(
            run_dir,
            backend=backend,
            identity=CheckpointIdentity(
                policy_digest="p", bank_digest="b", runtime_contract_digest="r",
                environment_digest="e", data_digest="d", global_step=2,
                batch_identity="b", method="rl_only",
            ),
        )
    out_q.put({"rank": rank, "digest": digest, "phase": phase})


def _worker_continuous(rank, port, out_q):
    _env(rank, port)
    from rsi.training.distributed import all_reduce_grads, init_from_env
    from rsi.training.hf_reference import HFReferenceBackend
    from rsi.training.lora import adapter_digest, lora_state_dict

    info = init_from_env()
    torch.manual_seed(42)
    from rsi.providers.tiny_hf import build_tiny_model
    model = build_tiny_model(hidden=32, layers=1, heads=2)
    backend = HFReferenceBackend(model=model, lr=1e-2, device="cpu")
    backend.grad_sync_hook = lambda: all_reduce_grads(model, info)
    _train_two_steps(backend, info, rank, n=4)
    out_q.put({"rank": rank, "digest": adapter_digest(lora_state_dict(model))})


def _worker_global_metrics(rank, port, out_q):
    _env(rank, port)
    from rsi.training.distributed import all_reduce_sum, init_from_env

    info = init_from_env()
    # rank0 reward 0.0, rank1 reward 1.0 — the global mean MUST be 0.5
    local_rewards = [0.0] if rank == 0 else [1.0]
    _s = all_reduce_sum([sum(local_rewards), float(len(local_rewards))], info)
    gmean = _s[0] / max(1.0, _s[1])
    out_q.put({"rank": rank, "global_mean": gmean})


# ---------------------------------------------------------------------------
# tests


def test_joint_two_rank_one_empty():
    res = _run_two(_worker_one_empty)
    assert res[0]["steps"] == 1 and res[0]["skip"] is None
    # rank1 is locally empty but must take the SAME step (global signal exists)
    assert res[1]["steps"] == 1 and res[1]["skip"] is None
    # identical parameter digests after the shared SUM-grad update
    assert abs(res[0]["digest"] - res[1]["digest"]) < 1e-6


def test_initial_lora_broadcast():
    # without broadcast, per-rank seeds give DIFFERENT A coordinates
    res = _run_two(_worker_lora_broadcast, ("none",))
    assert res[0]["a_changed"] is False and res[1]["a_changed"] is False
    assert abs(res[0]["a_sum"] - res[1]["a_sum"]) > 0.0
    # with broadcast + consistency verification both ranks pass
    res2 = _run_two(_worker_lora_broadcast, ("broadcast",))
    assert res2[0]["a_sum"] > 0.0 and res2[1]["a_sum"] > 0.0


def test_resume_all_ranks_equivalence(tmp_path):
    """4 continuous steps ≡ 2 steps + atomic save + ALL-rank strict resume + 2 steps."""
    run_dir = Path(tmp_path) / "ck"
    base = _run_two(_worker_continuous)
    res1 = _run_two(_worker_resume, (str(run_dir), "save"))
    # rank0 and rank1 must agree on the digest at save time (shared optimizer step)
    assert res1[0]["digest"] == res1[1]["digest"], "ranks diverged before save"
    res2 = _run_two(_worker_resume, (str(run_dir), "resume"))
    assert res2[0]["digest"] == base[0]["digest"], "2+resume+2 must equal 4 continuous steps"
    assert res2[1]["digest"] == res2[0]["digest"], "ranks diverged after resume"


def test_global_metrics_rank0_zero():
    res = _run_two(_worker_global_metrics)
    for r in res.values():
        assert abs(r["global_mean"] - 0.5) < 1e-9
