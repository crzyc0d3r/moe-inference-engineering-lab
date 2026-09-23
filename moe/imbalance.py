"""Expert load imbalance and the rank-level tail it produces.

Routing rarely divides work evenly. If one expert receives half the
assignments, its GPU processes a much larger matrix while the others finish
early and wait -- and the layer cannot complete until every contribution
returns. The slowest participating GPU sets step latency.

A balanced daily histogram hides this. Imbalance has to be measured per serving
step, per GPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .placement import Placement


@dataclass
class ImbalanceReport:
    """Per-step skew measurements for one MoE layer."""

    assignments_per_expert: np.ndarray
    assignments_per_gpu: np.ndarray
    step_time_s: float
    idle_time_by_gpu: np.ndarray

    @property
    def max_over_mean(self) -> float:
        """Classic skew ratio. 1.0 is perfectly even; higher is more skewed."""
        m = float(self.assignments_per_gpu.mean())
        return 0.0 if m == 0 else float(self.assignments_per_gpu.max()) / m

    @property
    def straggler_gpu(self) -> int:
        return int(np.argmax(self.assignments_per_gpu))

    @property
    def idle_fraction(self) -> float:
        """Share of aggregate GPU time spent waiting on the straggler."""
        total = self.step_time_s * self.assignments_per_gpu.shape[0]
        return 0.0 if total == 0 else float(self.idle_time_by_gpu.sum()) / total

    def coefficient_of_variation(self) -> float:
        m = float(self.assignments_per_gpu.mean())
        return 0.0 if m == 0 else float(self.assignments_per_gpu.std()) / m

    def summary(self) -> dict[str, float]:
        return {
            "max_over_mean": self.max_over_mean,
            "coefficient_of_variation": self.coefficient_of_variation(),
            "straggler_gpu": float(self.straggler_gpu),
            "step_time_s": self.step_time_s,
            "idle_fraction": self.idle_fraction,
        }


def analyze_step(assignment_counts: np.ndarray, placement: Placement,
                 seconds_per_row: float = 1e-6) -> ImbalanceReport:
    """Attribute expert assignment counts to GPUs and derive the step tail.

    Each GPU's work is the assignments of the experts it hosts; replicas split
    an expert's rows evenly across its copies. Step time is the *slowest* GPU,
    not the average, which is why average utilization cannot explain MoE tails.
    """
    num_gpus = placement.topology.num_gpus
    per_gpu = np.zeros(num_gpus, dtype=np.float64)
    for expert, count in enumerate(assignment_counts):
        gpus = placement.expert_to_gpus.get(expert, [])
        if not gpus or count == 0:
            continue
        share = count / len(gpus)
        for g in gpus:
            per_gpu[g] += share

    gpu_time = per_gpu * seconds_per_row
    step_time = float(gpu_time.max()) if num_gpus else 0.0
    idle = step_time - gpu_time
    return ImbalanceReport(assignments_per_expert=np.asarray(assignment_counts),
                           assignments_per_gpu=per_gpu, step_time_s=step_time,
                           idle_time_by_gpu=idle)


def rebalance_by_replication(assignment_counts: np.ndarray, placement: Placement,
                             budget: int) -> list[tuple[int, int]]:
    """Greedily add replicas of the hottest experts onto the idlest GPUs.

    Rebalancing changes physical destinations only; the logical experts the
    model selected and their intended outputs are untouched. Each replica costs
    GPU memory that the KV cache then cannot use, and a short traffic spike may
    be over before the move completes.
    """
    moves: list[tuple[int, int]] = []
    for _ in range(budget):
        report = analyze_step(assignment_counts, placement)
        hot_gpu = report.straggler_gpu
        candidates = [e for e, g in placement.expert_to_gpus.items() if hot_gpu in g]
        if not candidates:
            break
        expert = max(candidates, key=lambda e: assignment_counts[e] / placement.replica_count(e))
        target = int(np.argmin(report.assignments_per_gpu))
        if target == hot_gpu or target in placement.expert_to_gpus[expert]:
            break
        placement.replicate(expert, target)
        moves.append((expert, target))
    return moves
