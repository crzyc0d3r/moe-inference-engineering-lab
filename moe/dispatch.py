"""Dispatch and combine: turning routing decisions into contiguous matrices.

The router decides per token, but a GPU cannot efficiently launch one tiny
expert operation at a time. Dispatch therefore *permutes* token rows into
expert order so each expert receives one contiguous matrix, and records the
inverse mapping that combine needs to put results back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .router import RoutingResult


@dataclass
class Assignments:
    """The flat (token, expert, weight) triples produced by routing.

    One row here is one assignment. ``token_id`` is what lets combine return a
    result to the token that produced it.
    """

    token_id: np.ndarray  # (A,) int
    expert_id: np.ndarray  # (A,) int
    weight: np.ndarray  # (A,) float

    def __len__(self) -> int:
        return int(self.token_id.shape[0])


def build_assignments(routing: RoutingResult, shared_weight: float = 1.0) -> Assignments:
    """Flatten a routing result into assignments, shared experts included."""
    token_id = np.repeat(np.arange(routing.num_tokens), routing.top_k)
    expert_id = routing.expert_ids.ravel()
    weight = routing.weights.ravel().astype(np.float64)

    if routing.shared_experts:
        n = routing.num_tokens
        extra_tokens = np.tile(np.arange(n), len(routing.shared_experts))
        extra_experts = np.repeat(np.asarray(routing.shared_experts), n)
        extra_weights = np.full(extra_tokens.shape, float(shared_weight))
        token_id = np.concatenate([token_id, extra_tokens])
        expert_id = np.concatenate([expert_id, extra_experts])
        weight = np.concatenate([weight, extra_weights])

    return Assignments(token_id=token_id.astype(np.int64),
                       expert_id=expert_id.astype(np.int64), weight=weight)


@dataclass
class Permutation:
    """The row reordering that gives every expert a contiguous matrix.

    ``order`` maps permuted position -> assignment index. ``inverse`` is the
    mapping combine uses to walk back; keeping it is what makes the permutation
    reversible without re-running the router.
    """

    order: np.ndarray
    inverse: np.ndarray
    group_offsets: np.ndarray  # (num_experts + 1,)

    def counts(self) -> np.ndarray:
        return np.diff(self.group_offsets)


def permute(assignments: Assignments, num_experts: int) -> Permutation:
    """Sort assignments by destination expert and record the inverse mapping."""
    order = np.argsort(assignments.expert_id, kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.shape[0])
    counts = np.bincount(assignments.expert_id, minlength=num_experts)
    group_offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return Permutation(order=order, inverse=inverse, group_offsets=group_offsets)


def gather_rows(x: np.ndarray, assignments: Assignments, perm: Permutation) -> np.ndarray:
    """Materialize the permuted row matrix that the expert kernels consume.

    Every assignment carries a full copy of its token's hidden vector; this is
    exactly why the dispatch payload counts assignments rather than tokens.
    """
    return x[assignments.token_id[perm.order]]


def combine(expert_out: np.ndarray, assignments: Assignments, perm: Permutation,
            num_tokens: int) -> np.ndarray:
    """Unpermute, apply routing weights, and sum contributions per token.

    The inverse mapping recorded during permutation is what makes this cheap:
    combine never re-runs the router, it just walks rows back to the token IDs
    stored alongside them.
    """
    restored = expert_out[perm.inverse]
    weighted = restored * assignments.weight[:, None].astype(expert_out.dtype)

    # Fast path: with no shared experts the assignment order is exactly
    # ``repeat(arange(T), K)``, so the scatter-add is a contiguous reduction.
    n = weighted.shape[0]
    if n and n % num_tokens == 0 and _is_block_layout(assignments.token_id, num_tokens):
        return weighted.reshape(num_tokens, -1, weighted.shape[1]).sum(axis=1)

    out = np.zeros((num_tokens, expert_out.shape[1]), dtype=expert_out.dtype)
    np.add.at(out, assignments.token_id, weighted)
    return out


def _is_block_layout(token_id: np.ndarray, num_tokens: int) -> bool:
    k = token_id.shape[0] // num_tokens
    expected = np.repeat(np.arange(num_tokens), k)
    return token_id.shape[0] == expected.shape[0] and bool(np.array_equal(token_id, expected))
