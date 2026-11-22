"""Multi-node / multi-GPU data-parallel plumbing for HarnessOPD training.

torchrun-launched ranks each collect their shard of the on-policy batch
serially on their own GPU, then synchronize:

1. global normalizers (Σ action tokens / Σ OPD weights) via one all_reduce,
2. batch-centered advantages via the global mean reward,
3. gradients via ``all_reduce(SUM)`` on trainable (LoRA) parameters,
4. one identical optimizer step per rank per batch.

Manual SUM grad reduction (not DDP mean-reduction) keeps the loss scaling
convention simple: local losses are already divided by the GLOBAL normalizers,
so summing gradients yields the exact full-batch gradient
(``test_distributed_normalization``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class DistInfo:
    rank: int
    world_size: int
    local_rank: int
    device: str

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_from_env() -> DistInfo:
    """Initialize from torchrun env (RANK/WORLD_SIZE/LOCAL_RANK).

    Single-process fallback: world_size=1, device cuda if available else cpu.
    """
    import os

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if world_size > 1:
        import datetime

        import torch
        import torch.distributed as dist

        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            # pmhlp postmortem: the default 600s NCCL watchdog killed the pilot
            # — AlfWorld episode rollouts straggle 10-60min per episode (48
            # actions × ~30s), so fast ranks hit the mean-reward ALLREDUCE and
            # timed out while a slow rank was still legitimately rolling out.
            # Real envs need a timeout ≥ the max per-rank rollout time; 4h
            # covers a two-episode straggle at the slowest observed pace.
            timeout_min = int(os.environ.get("RSI_DIST_TIMEOUT_MINUTES", "240"))
            dist.init_process_group(
                backend="nccl" if use_cuda else "gloo",
                timeout=datetime.timedelta(minutes=timeout_min),
            )
        device = f"cuda:{local_rank}" if use_cuda else "cpu"
        return DistInfo(rank=rank, world_size=world_size, local_rank=local_rank, device=device)

    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        device = "cpu"
    return DistInfo(rank=0, world_size=1, local_rank=0, device=device)


def shard_items(items: Sequence[Any], rank: int, world_size: int) -> list[Any]:
    """Round-robin shard — deterministic across ranks (same input list)."""
    return [items[i] for i in range(rank, len(items), world_size)]


def all_reduce_sum(values: Sequence[float], dist_info: DistInfo) -> list[float]:
    if not dist_info.is_distributed:
        return [float(v) for v in values]
    import torch
    import torch.distributed as dist

    t = torch.tensor(list(values), dtype=torch.float64, device=dist_info.device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return [float(x) for x in t.tolist()]


def broadcast_object(obj: Any, dist_info: DistInfo, src: int = 0) -> Any:
    """Broadcast a picklable object from ``src`` to every rank.

    Used for the resume plan and small control-plane decisions: ALL ranks must
    agree on which checkpoint to restore (guide §7.1) — rank0-only selection
    with silent divergence on the others produced the "one rank resumed, the
    rest started fresh" failure mode.
    """
    if not dist_info.is_distributed:
        return obj
    import torch
    import torch.distributed as dist

    holder = [obj if dist_info.rank == src else None]
    dist.broadcast_object_list(holder, src=src)
    return holder[0]


def broadcast_trainable_parameters(model: Any, dist_info: DistInfo, src: int = 0) -> None:
    """Overwrite every trainable tensor with the ``src`` rank's values.

    LoRA A is randomly initialized per rank (kaiming on each rank's local RNG)
    — identical seeds are NOT trusted (guide §7.1: different A coordinates make
    the first SUM-grad update inconsistent).  Called once after LoRA attach
    before the first rollout; optimizer moments start at zero on every rank so
    a parameter broadcast is sufficient at init.
    """
    if not dist_info.is_distributed:
        return
    import torch
    import torch.distributed as dist

    for p in model.parameters():
        if not p.requires_grad:
            continue
        work = p.detach().clone() if dist_info.rank == src else p.detach()
        dist.broadcast(work, src=src)
        if dist_info.rank != src:
            with torch.no_grad():
                p.copy_(work)


def verify_rank_consistency(
    model: Any,
    optimizer: Any = None,
    *,
    global_optimizer_step: int | None = None,
    rollout_batch_index: int | None = None,
    dist_info: DistInfo | None = None,
) -> dict[str, Any]:
    """All-reduce digest heads of trainable params (+ optimizer moments) and
    raise if any rank disagrees.

    Returns the agreed digests on every rank.  A param digest uses the sum of
    abs() and the element count (cheap, order-independent, world-consistent);
    it is a consistency check, not a content identity (checkpoint.py carries
    the full content hash).
    """
    import torch
    import torch.distributed as dist

    def _digest(tensor: Any) -> float:
        return float(tensor.detach().abs().sum().item()) + float(tensor.numel())

    local: list[float] = []
    for p in model.parameters():
        if p.requires_grad:
            local.append(_digest(p))
    if optimizer is not None:
        state = getattr(optimizer, "state", None) or {}
        for _k, v in sorted(state.items(), key=lambda kv: str(kv[0])):
            for _mk in sorted(v.keys()):
                mv = v[_mk]
                if hasattr(mv, "abs") and hasattr(mv, "numel") and mv.numel() > 0:
                    local.append(_digest(mv))
    if global_optimizer_step is not None:
        local.append(float(global_optimizer_step) + 1.0)
    if rollout_batch_index is not None:
        local.append(float(rollout_batch_index) + 1.0)

    if dist_info is None or not dist_info.is_distributed:
        return {"param_digest_sum": sum(local), "consistent": True}

    t = torch.tensor(local, dtype=torch.float64, device=dist_info.device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    mins = t.tolist()
    t2 = torch.tensor(local, dtype=torch.float64, device=dist_info.device)
    dist.all_reduce(t2, op=dist.ReduceOp.MAX)
    maxs = t2.tolist()
    mismatches = [i for i, (lo, hi) in enumerate(zip(mins, maxs)) if abs(hi - lo) > 1e-9 * max(1.0, abs(lo))]
    if mismatches:
        raise RuntimeError(
            f"rank state mismatch at vector positions {mismatches[:8]} "
            f"(of {len(local)} total) — ranks are NOT in the same training "
            "state; refusing to continue (guide §7.1 fail-closed)"
        )
    return {"param_digest_sum": float(sum(local)), "consistent": True}


def all_reduce_grads(model: Any, dist_info: DistInfo) -> None:
    """SUM-reduce gradients of trainable params across ranks (in place).

    Every trainable param gets a grad tensor on every rank first (zero-filled
    when that rank had no rows this batch) so the collective is uniform — a
    skipped all_reduce on any rank deadlocks the whole job.
    """
    if not dist_info.is_distributed:
        return
    import torch
    import torch.distributed as dist

    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)


def barrier(dist_info: DistInfo) -> None:
    if not dist_info.is_distributed:
        return
    import torch.distributed as dist

    dist.barrier()
