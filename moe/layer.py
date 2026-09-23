"""The full single-GPU MoE layer, instrumented one stage at a time.

A single combined "MoE time" number cannot tell you which stage is slow. This
layer times routing, permutation, expert GEMM, and combine separately, because
on small decode batches the row movement can cost as much as the arithmetic.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .dispatch import build_assignments, combine, gather_rows, permute
from .experts import ExpertBank, GroupedGemmStats, grouped_gemm
from .router import Router


@dataclass
class StageTimings:
    """Wall-clock seconds per stage of one MoE layer step."""

    routing: float = 0.0
    permutation: float = 0.0
    expert_gemm: float = 0.0
    combine: float = 0.0

    @property
    def total(self) -> float:
        return self.routing + self.permutation + self.expert_gemm + self.combine

    def shares(self) -> dict[str, float]:
        t = self.total or 1.0
        return {k: v / t for k, v in asdict(self).items()}

    def slowest_stage(self) -> str:
        return max(asdict(self).items(), key=lambda kv: kv[1])[0]


@dataclass
class StepResult:
    """Everything one layer step produced, activations and measurements alike."""

    output: np.ndarray
    timings: StageTimings
    gemm: GroupedGemmStats
    assignment_counts: np.ndarray
    num_tokens: int
    num_assignments: int

    @property
    def rows_per_active_expert(self) -> float:
        active = int((self.assignment_counts > 0).sum())
        return 0.0 if active == 0 else self.num_assignments / active


@dataclass
class MoELayer:
    """Router + expert bank + the dispatch/combine machinery around them.

    ``fused`` models kernel fusion by skipping the separate materialization of
    intermediate activations in the timing model. Fusion removes boundaries
    between supported operations; it does not enlarge expert batches and does
    not change which experts the router picked.
    """

    router: Router
    experts: ExpertBank
    group_size: int = 0
    pad_to: int = 0
    fused: bool = False

    def __post_init__(self) -> None:
        if self.router.num_experts != self.experts.num_experts:
            raise ValueError("router and expert bank disagree on num_experts")
        if self.router.hidden_size != self.experts.hidden_size:
            raise ValueError("router and expert bank disagree on hidden_size")

    def step(self, x: np.ndarray, top_k: int | None = None,
             reference_k: int | None = None) -> StepResult:
        """Run one MoE layer over a (T, hidden) activation batch."""
        t0 = time.perf_counter()
        routing = self.router.route(x, top_k=top_k, reference_k=reference_k)
        assignments = build_assignments(routing)
        t1 = time.perf_counter()

        perm = permute(assignments, self.experts.num_experts)
        rows = gather_rows(x.astype(self.experts.dtype), assignments, perm)
        t2 = time.perf_counter()

        expert_out, gemm = grouped_gemm(self.experts, rows, perm.group_offsets,
                                        group_size=self.group_size, pad_to=self.pad_to)
        t3 = time.perf_counter()

        out = combine(expert_out, assignments, perm, routing.num_tokens)
        t4 = time.perf_counter()

        timings = StageTimings(routing=t1 - t0, permutation=t2 - t1,
                               expert_gemm=t3 - t2, combine=t4 - t3)
        if self.fused:
            # A fused path avoids writing some intermediates back to memory.
            # Model that as a discount on the movement stages only -- never on
            # the expert arithmetic, which fusion does not remove.
            timings.permutation *= 0.6
            timings.combine *= 0.6

        return StepResult(output=out, timings=timings, gemm=gemm,
                          assignment_counts=perm.counts(),
                          num_tokens=routing.num_tokens,
                          num_assignments=len(assignments))


def dense_reference(x: np.ndarray, experts: ExpertBank, expert_id: int = 0) -> np.ndarray:
    """A dense FFN over the same batch, for comparison.

    A dense layer runs one feed-forward network for every token: the weights
    that execute do not depend on the input at all.
    """
    return experts.forward_one(expert_id, x.astype(experts.dtype))
