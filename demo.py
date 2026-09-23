#!/usr/bin/env python3
"""The worked example from first principles: four tokens, four experts, top-2.

Run:  python demo.py
"""

import numpy as np

from moe.dispatch import build_assignments, combine, gather_rows, permute
from moe.experts import ExpertBank, grouped_gemm
from moe.router import RoutingResult

HIDDEN = 8


def main() -> None:
    # The routing decisions are fixed here so the arithmetic is checkable by hand.
    expert_ids = np.array([[0, 2], [0, 2], [0, 1], [1, 3]])
    weights = np.array([[0.7, 0.3], [0.4, 0.6], [0.7, 0.3], [0.8, 0.2]])
    routing = RoutingResult(expert_ids=expert_ids, weights=weights,
                            scores=np.zeros((4, 4)))

    print("Router decisions (4 tokens, 4 experts, top-2):")
    for t in range(4):
        pairs = ", ".join(f"E{e + 1} @ {w}" for e, w in zip(expert_ids[t], weights[t]))
        print(f"  T{t + 1} selects {pairs}")

    assignments = build_assignments(routing)
    print(f"\n{routing.num_tokens} tokens -> {len(assignments)} assignments. "
          "An expert batch counts assignments, not unique source tokens.")

    perm = permute(assignments, num_experts=4)
    counts = perm.counts()
    print("\nDispatch groups assignments by expert:")
    for e in range(4):
        lo, hi = perm.group_offsets[e], perm.group_offsets[e + 1]
        tokens = [f"T{assignments.token_id[i] + 1}" for i in perm.order[lo:hi]]
        print(f"  E{e + 1} receives {', '.join(tokens) or '(nothing)':<14} "
              f"-> a {counts[e]}-row matrix")

    x = np.random.default_rng(0).normal(size=(4, HIDDEN)).astype(np.float32)
    bank = ExpertBank(num_experts=4, hidden_size=HIDDEN, intermediate_size=16, seed=1)
    rows = gather_rows(x, assignments, perm)
    expert_out, stats = grouped_gemm(bank, rows, perm.group_offsets)
    print(f"\nGrouped GEMM: {stats.active_experts} active experts, "
          f"{stats.kernel_launches} launch(es), {stats.rows_executed} rows executed")

    out = combine(expert_out, assignments, perm, num_tokens=4)
    print("\nCombine walks the inverse mapping back, scales by the routing")
    print("weight, and sums contributions sharing a token ID:")
    t1 = 0.7 * bank.forward_one(0, x[0:1])[0] + 0.3 * bank.forward_one(2, x[0:1])[0]
    print(f"  T1 direct weighted sum : {t1[:4].round(4)}")
    print(f"  T1 via dispatch/combine: {out[0][:4].round(4)}")
    assert np.allclose(out[0], t1, rtol=1e-4, atol=1e-5)
    print("\n  The two agree, which is what makes the permutation safe.")


if __name__ == "__main__":
    main()
