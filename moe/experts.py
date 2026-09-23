"""The expert feed-forward networks and the grouped GEMM that executes them."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


@dataclass
class ExpertBank:
    """``num_experts`` independent feed-forward networks of identical shape.

    Each expert is a SwiGLU-style MLP: two input projections (gate and up) and
    one output projection. Every expert transforms the *same* kind of token
    vector; they differ only in their weights.
    """

    num_experts: int
    hidden_size: int
    intermediate_size: int
    seed: int = 0
    dtype: np.dtype = np.float32
    w_gate: np.ndarray = field(init=False, repr=False)
    w_up: np.ndarray = field(init=False, repr=False)
    w_down: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        s1 = 1.0 / np.sqrt(self.hidden_size)
        s2 = 1.0 / np.sqrt(self.intermediate_size)
        shape_in = (self.num_experts, self.hidden_size, self.intermediate_size)
        shape_out = (self.num_experts, self.intermediate_size, self.hidden_size)
        self.w_gate = rng.normal(0.0, s1, shape_in).astype(self.dtype)
        self.w_up = rng.normal(0.0, s1, shape_in).astype(self.dtype)
        self.w_down = rng.normal(0.0, s2, shape_out).astype(self.dtype)

    @property
    def params_per_expert(self) -> int:
        return 3 * self.hidden_size * self.intermediate_size

    @property
    def total_expert_params(self) -> int:
        return self.num_experts * self.params_per_expert

    def forward_one(self, expert_id: int, rows: np.ndarray) -> np.ndarray:
        """Run one expert over its own contiguous matrix of rows."""
        if rows.shape[0] == 0:
            return np.zeros((0, self.hidden_size), dtype=self.dtype)
        h = silu(rows @ self.w_gate[expert_id]) * (rows @ self.w_up[expert_id])
        return h @ self.w_down[expert_id]


@dataclass
class GroupedGemmStats:
    """What a grouped GEMM actually changed, and what it did not."""

    kernel_launches: int
    rows_executed: int
    padded_rows: int
    active_experts: int
    group_sizes: tuple[int, ...]

    @property
    def wasted_row_fraction(self) -> float:
        return 0.0 if self.rows_executed == 0 else self.padded_rows / self.rows_executed


def grouped_gemm(bank: ExpertBank, permuted_rows: np.ndarray, group_offsets: np.ndarray,
                 group_size: int = 0, pad_to: int = 0) -> tuple[np.ndarray, GroupedGemmStats]:
    """Execute the per-expert matrices.

    ``permuted_rows`` is already sorted by expert, so expert ``e`` owns the
    contiguous slice ``[group_offsets[e], group_offsets[e + 1])``.

    ``group_size`` is how many expert matrices share one kernel launch. It only
    changes the *launch count*: grouping packs existing work into fewer launches
    and cannot create work for an expert that received no token. ``group_size=0``
    means one launch per active expert.

    ``pad_to`` rounds each expert matrix up to a multiple of that many rows.
    Fixed shapes are easier for a kernel to schedule, at the cost of arithmetic
    on padded rows that carry no token. Padded rows are computed and discarded,
    so the returned activations are unchanged -- only the cost accounting moves.
    """
    num_experts = bank.num_experts
    out = np.zeros((permuted_rows.shape[0], bank.hidden_size), dtype=bank.dtype)

    sizes: list[int] = []
    padded_rows = 0
    rows_executed = 0
    active = 0
    for e in range(num_experts):
        lo, hi = int(group_offsets[e]), int(group_offsets[e + 1])
        n = hi - lo
        sizes.append(n)
        if n == 0:
            continue
        active += 1
        block = permuted_rows[lo:hi]
        if pad_to > 1:
            target = int(np.ceil(n / pad_to) * pad_to)
            if target > n:
                pad = np.zeros((target - n, bank.hidden_size), dtype=bank.dtype)
                block = np.concatenate([block, pad], axis=0)
                padded_rows += target - n
        rows_executed += block.shape[0]
        out[lo:hi] = bank.forward_one(e, block)[:n]

    launches = active if group_size <= 0 else int(np.ceil(active / group_size)) if active else 0
    stats = GroupedGemmStats(kernel_launches=launches, rows_executed=rows_executed,
                             padded_rows=padded_rows, active_experts=active,
                             group_sizes=tuple(sizes))
    return out, stats
