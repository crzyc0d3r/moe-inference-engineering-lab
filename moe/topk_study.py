"""The model-correctness boundary: which optimizations change the output.

Optimizations split into two groups.

* **Execution-preserving** -- fusion, grouped GEMM, placement, communication
  overlap. They change how the work is done. Small floating-point differences
  can still appear, but logical expert selection is unchanged.
* **Output-changing** -- quantization changes stored or transmitted numbers;
  reducing top-k removes expert functions from the weighted sum entirely.
  Both require quality testing on the target workload, not just benchmarks.

Reducing top-k is *not* a cheaper form of expert parallelism. Expert
parallelism changes where selected computation runs; lower top-k changes which
computation runs at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .layer import MoELayer


@dataclass
class TopKComparison:
    """One reduced-top-k setting measured against the full-k reference output."""

    executed_k: int
    reference_k: int
    mean_abs_error: float
    relative_error: float
    cosine_similarity: float
    assignments: int

    def describe(self) -> str:
        return (f"k={self.executed_k} (mass from k={self.reference_k}): "
                f"rel_err={self.relative_error:.4f}, cos={self.cosine_similarity:.4f}, "
                f"assignments={self.assignments}")


def topk_reduction_study(layer: MoELayer, x: np.ndarray, full_k: int,
                         reduced_ks: tuple[int, ...] = (),
                         adjusted_reference: bool = True) -> list[TopKComparison]:
    """Compare reduced-top-k outputs against the model's own full-k output.

    Two ways to handle the weights of the surviving experts:

    * ``adjusted_reference=False`` -- renormalize the kept weights so they sum
      to one. This is the obvious move and it is also the aggressive one: the
      dropped experts' mass is redistributed onto the survivors, which inflates
      their contributions.
    * ``adjusted_reference=True`` -- rescale the kept weights to carry the
      normalization mass of the *full* reference set instead. Fewer experts
      still execute, but the combined scale stays close to what the model
      intended, so the output drifts less.

    Published results using a larger reference set report a far smaller accuracy
    loss than naive reduction at the same halved expert compute. Those are
    measurements on specific checkpoints and evaluations; they do not establish
    that halving top-k is generally safe. Perplexity and task accuracy have been
    observed to prefer different settings.
    """
    reference = layer.step(x, top_k=full_k).output
    ref_norm = np.linalg.norm(reference) or 1.0

    results: list[TopKComparison] = []
    for k in reduced_ks:
        # reference_k == num_experts means "all the softmax mass", i.e. plain
        # renormalization of the survivors to sum to one.
        ref_k = full_k if adjusted_reference else layer.router.num_experts
        res = layer.step(x, top_k=k, reference_k=ref_k)
        diff = res.output - reference
        cos = float((res.output.ravel() @ reference.ravel()) /
                    ((np.linalg.norm(res.output) or 1.0) * ref_norm))
        results.append(TopKComparison(
            executed_k=k, reference_k=ref_k,
            mean_abs_error=float(np.abs(diff).mean()),
            relative_error=float(np.linalg.norm(diff) / ref_norm),
            cosine_similarity=cos, assignments=res.num_assignments))
    return results


def quantization_error(x: np.ndarray, bits: int = 8) -> tuple[np.ndarray, float]:
    """Symmetric per-tensor quantize/dequantize, returning the round-trip error.

    Quantizing activations *before* dispatch sends fewer bytes over the network
    but moves conversion work earlier; dispatching at higher precision and
    quantizing before expert computation trades the opposite way. Either way the
    numbers change, so this is a model change, not just a performance change.
    """
    qmax = 2 ** (bits - 1) - 1
    scale = float(np.abs(x).max()) / qmax or 1.0
    q = np.clip(np.round(x / scale), -qmax - 1, qmax)
    deq = q * scale
    return deq, float(np.abs(deq - x).mean())
