"""Token-to-expert routing: the scoring and top-k stage of an MoE layer.

The router runs *inside* a layer and picks which expert feed-forward networks
process each token. It is unrelated to application-level model routing, which
picks an entire LLM for a whole request.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RoutingResult:
    """The output of one routing decision for a batch of tokens.

    An *assignment* is one (token, expert) pair. A batch of ``T`` tokens routed
    top-``K`` produces ``T * K`` assignments, not ``T`` -- this distinction
    drives every downstream size estimate in the serving path.
    """

    expert_ids: np.ndarray  # (T, K) int - selected expert per token
    weights: np.ndarray  # (T, K) float - routing weight per selection
    scores: np.ndarray  # (T, E) float - raw router scores, kept for analysis
    shared_experts: tuple[int, ...] = ()

    @property
    def num_tokens(self) -> int:
        return int(self.expert_ids.shape[0])

    @property
    def top_k(self) -> int:
        return int(self.expert_ids.shape[1])

    @property
    def num_assignments(self) -> int:
        """Routed assignments plus one per shared expert per token."""
        return self.num_tokens * (self.top_k + len(self.shared_experts))

    def assignment_counts(self, num_experts: int) -> np.ndarray:
        """Rows each expert receives. Index ``e`` is expert ``e``'s row count."""
        counts = np.bincount(self.expert_ids.ravel(), minlength=num_experts)
        for e in self.shared_experts:
            counts[e] += self.num_tokens
        return counts.astype(np.int64)


@dataclass
class Router:
    """Scores every eligible expert for every token, then keeps the top ``k``.

    ``normalization`` selects how the surviving routing weights are rescaled.
    Architectures differ here, and the choice is not cosmetic: it decides the
    total mass applied to the weighted sum of expert outputs.

    * ``"softmax_then_topk"`` -- softmax over all experts, then keep the top-k
      weights as-is. The kept mass is less than one and shrinks as k shrinks.
    * ``"topk_then_softmax"`` -- keep the top-k scores, then softmax over just
      those. The kept mass is always exactly one.
    * ``"none"`` -- raw scores, useful for isolating normalization effects.

    ``shared_experts`` are experts that process *every* token regardless of the
    router. Only architectures designed with them (DeepSeekMoE-style shared
    expert isolation) should set this; do not assume a model has them.
    """

    num_experts: int
    hidden_size: int
    top_k: int = 2
    normalization: str = "softmax_then_topk"
    shared_experts: tuple[int, ...] = ()
    seed: int = 0
    _w: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        if self.normalization not in {"softmax_then_topk", "topk_then_softmax", "none"}:
            raise ValueError(f"unknown normalization {self.normalization!r}")
        for e in self.shared_experts:
            if not 0 <= e < self.num_experts:
                raise ValueError(f"shared expert {e} out of range")
        rng = np.random.default_rng(self.seed)
        # The router is itself a small learned projection: hidden -> num_experts.
        self._w = rng.normal(0.0, 1.0 / np.sqrt(self.hidden_size),
                             size=(self.hidden_size, self.num_experts))

    def score(self, x: np.ndarray) -> np.ndarray:
        """Raw router logits, shape (T, num_experts)."""
        return x @ self._w

    def route(self, x: np.ndarray, top_k: int | None = None,
              reference_k: int | None = None) -> RoutingResult:
        """Route a (T, hidden) batch.

        ``top_k`` overrides the configured k for this call, which is how the
        top-k reduction study executes fewer experts than the model selects.

        ``reference_k`` only affects ``softmax_then_topk``: weights are taken
        from the top-``reference_k`` softmax mass but only ``top_k`` experts are
        executed. Running with ``reference_k > top_k`` keeps the normalization
        mass of the larger set while halving executed expert compute, which is
        the adjusted-reference-mass idea from training-free top-k reduction.
        """
        k = self.top_k if top_k is None else top_k
        if not 1 <= k <= self.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        ref_k = k if reference_k is None else reference_k
        if not k <= ref_k <= self.num_experts:
            raise ValueError("reference_k must be in [top_k, num_experts]")

        scores = self.score(x)
        order = np.argsort(-scores, axis=1, kind="stable")
        ref_idx = order[:, :ref_k]
        idx = order[:, :k]

        if self.normalization == "none":
            w = np.take_along_axis(scores, idx, axis=1)
        elif self.normalization == "topk_then_softmax":
            kept = np.take_along_axis(scores, idx, axis=1)
            w = _softmax(kept)
        else:  # softmax_then_topk
            full = _softmax(scores)
            ref_mass = np.take_along_axis(full, ref_idx, axis=1).sum(axis=1, keepdims=True)
            kept = np.take_along_axis(full, idx, axis=1)
            # Rescale the executed weights so they carry the reference set's
            # mass. With reference_k == k this is a no-op scale of 1.0.
            kept_mass = np.clip(kept.sum(axis=1, keepdims=True), 1e-12, None)
            w = kept * (ref_mass / kept_mass) if ref_k != k else kept

        return RoutingResult(expert_ids=idx.astype(np.int64), weights=w,
                             scores=scores, shared_experts=self.shared_experts)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
