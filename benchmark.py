#!/usr/bin/env python3
"""Change one serving decision at a time and report what moved.

Useful benchmarking here means holding the checkpoint, precision, prompts,
output limits, and arrival pattern fixed, then varying exactly one thing --
the parallel layout, the kernel path, or the concurrency.

Run:  python benchmark.py [--experts 128] [--top-k 8] [--hidden 2048]
"""

from __future__ import annotations

import argparse

import numpy as np

from moe.diagnose import diagnose, format_table
from moe.dispatch import build_assignments
from moe.experts import ExpertBank
from moe.imbalance import analyze_step, rebalance_by_replication
from moe.layer import MoELayer
from moe.memory import QWEN3_30B_A3B, ParallelLayout
from moe.placement import (Placement, Topology, account_communication,
                           dispatch_payload_upper_bound)
from moe.router import Router
from moe.topk_study import topk_reduction_study


def build(args) -> tuple[MoELayer, np.ndarray]:
    router = Router(num_experts=args.experts, hidden_size=args.hidden,
                    top_k=args.top_k, seed=args.seed)
    experts = ExpertBank(num_experts=args.experts, hidden_size=args.hidden,
                         intermediate_size=args.intermediate, seed=args.seed)
    layer = MoELayer(router=router, experts=experts)
    x = np.random.default_rng(args.seed).normal(size=(args.tokens, args.hidden))
    return layer, x.astype(np.float32)


def sweep_batch_shape(layer: MoELayer, hidden: int, seed: int) -> None:
    """Decode-like versus prefill-like batches, same layer, same weights."""
    print("\n== Batch shape sweep (the only variable is token count) ==")
    header = f"{'tokens':>8} {'phase':>8} {'rows/expert':>12} {'gemm share':>11} {'move share':>11}"
    print(header)
    print("-" * len(header))
    rng = np.random.default_rng(seed)
    for tokens in (1, 4, 16, 64, 256, 1024):
        x = rng.normal(size=(tokens, hidden)).astype(np.float32)
        res = layer.step(x)
        s = res.timings.shares()
        phase = "decode" if tokens <= 16 else "prefill"
        move = s["permutation"] + s["combine"]
        print(f"{tokens:>8} {phase:>8} {res.rows_per_active_expert:>12.1f} "
              f"{s['expert_gemm']:>10.1%} {move:>10.1%}")
    print("\nSmall batches leave each expert one or two rows, so moving rows can\n"
          "cost as much as multiplying them. Larger batches make matrix\n"
          "efficiency the thing that matters.")


def sweep_kernel_path(layer: MoELayer, x: np.ndarray) -> None:
    """Grouping and padding change launches and wasted rows, not assignments."""
    print("\n== Kernel path (assignment count must stay constant) ==")
    header = f"{'group':>7} {'pad':>5} {'launches':>9} {'padded rows':>12} {'assignments':>12}"
    print(header)
    print("-" * len(header))
    for group_size, pad_to in ((0, 0), (4, 0), (8, 0), (8, 16), (8, 64)):
        layer.group_size, layer.pad_to = group_size, pad_to
        res = layer.step(x)
        print(f"{group_size or '-':>7} {pad_to or '-':>5} {res.gemm.kernel_launches:>9} "
              f"{res.gemm.padded_rows:>12} {res.num_assignments:>12}")
    layer.group_size, layer.pad_to = 0, 0
    print("\nGrouping packs existing expert work into fewer launches; it cannot\n"
          "create work for an expert that received no token.")


def sweep_placement(layer: MoELayer, x: np.ndarray, hidden: int) -> None:
    """Same routing, different physical destinations."""
    print("\n== Placement and communication domains ==")
    routing = layer.router.route(x)
    assignments = build_assignments(routing)
    topology = Topology(num_nodes=2, gpus_per_node=4)
    home = np.random.default_rng(0).integers(0, topology.num_gpus, size=routing.num_tokens)

    bound = dispatch_payload_upper_bound(routing.num_tokens, routing.top_k, hidden, 2.0)
    print(f"B(dispatch) upper bound = T x K x H x b = {bound / 1e6:.2f} MB "
          "(before any locality)")

    for name, placement in (("round-robin", Placement.round_robin(layer.experts.num_experts, topology)),
                            ("blocked", Placement.blocked(layer.experts.num_experts, topology))):
        acct = account_communication(assignments, home, placement, hidden)
        s = acct.summary()
        print(f"\n  {name}: intra-node {s['intra_node_bytes'] / 1e6:6.2f} MB | "
              f"inter-node {s['inter_node_bytes'] / 1e6:6.2f} MB | "
              f"local {s['local_bytes'] / 1e6:6.2f} MB | "
              f"transfer {s['transfer_time_s'] * 1e3:.2f} ms")
        report = analyze_step(routing.assignment_counts(layer.experts.num_experts), placement)
        r = report.summary()
        print(f"    skew max/mean={r['max_over_mean']:.2f}, "
              f"straggler GPU={int(r['straggler_gpu'])}, idle={r['idle_fraction']:.1%}")

    print("\n  Replicating the hottest experts onto the idlest GPUs:")
    placement = Placement.round_robin(layer.experts.num_experts, topology)
    counts = routing.assignment_counts(layer.experts.num_experts)
    before = analyze_step(counts, placement).max_over_mean
    moves = rebalance_by_replication(counts, placement, budget=4)
    after = analyze_step(counts, placement).max_over_mean
    print(f"    {len(moves)} replica(s) added; skew {before:.2f} -> {after:.2f}")
    print("    Replicas cost GPU memory the KV cache can no longer use.")


def sweep_memory() -> None:
    """Residency is driven by the total parameter count. Never the activated one."""
    print("\n== Weight residency and parallel layouts ==")
    m = QWEN3_30B_A3B
    print(f"  total params      {m.total_params / 1e9:.1f} B")
    print(f"  activated params  {m.activated_params / 1e9:.1f} B  (executed path only)")
    print(f"  B(weights) = P x B(stored) at {m.bytes_per_param:.0f} bytes/param")
    print(f"  -> {m.weight_gb():.1f} GB decimal / {m.weight_gib():.1f} GiB binary, weights alone")
    wrong = m.activated_params * m.bytes_per_param / 1e9
    print(f"  (substituting activated params would say {wrong:.1f} GB -- that is the error)")
    print(f"  KV cache per token {m.kv_bytes_per_token() / 1024:.1f} KiB across {m.num_layers} layers")

    print(f"\n  {'layout':>16} {'GPUs':>5} {'fits':>6} {'KV tokens':>12}")
    for tp, dp in ((1, 1), (2, 1), (2, 2), (2, 4), (4, 2)):
        layout = ParallelLayout(tensor_parallel=tp, data_parallel=dp)
        cap = m.kv_token_capacity(80e9, layout)
        print(f"  {'TP' + str(tp) + '/DP' + str(dp):>16} {layout.gpus:>5} "
              f"{'yes' if m.fits(80e9, layout) else 'no':>6} {cap:>12,.0f}")
    print(f"\n  {ParallelLayout(2, 4).describe()}")
    print(f"  Minimum GPUs at 80 GB each: {m.min_gpus(80e9)} "
          "(precision, sharding, and KV capacity all move this)")


def sweep_topk(layer: MoELayer, x: np.ndarray, full_k: int) -> None:
    """Executing fewer experts is a model change, not a runtime change."""
    print("\n== Top-k reduction: a model-correctness boundary ==")
    reduced = tuple(k for k in (full_k // 2, max(1, full_k // 4)) if k >= 1)
    for adjusted in (False, True):
        label = "adjusted reference mass" if adjusted else "naive reduction"
        print(f"  {label}:")
        for c in topk_reduction_study(layer, x, full_k, reduced, adjusted_reference=adjusted):
            print(f"    {c.describe()}")
    print("\n  Expert parallelism changes where selected computation runs.\n"
          "  Lower top-k changes which computation runs. Not equivalent.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experts", type=int, default=32)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--intermediate", type=int, default=512)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    layer, x = build(args)
    print(f"MoE layer: {args.experts} experts, top-{args.top_k}, hidden={args.hidden}")
    print(f"Expert weights: {layer.experts.total_expert_params / 1e6:.1f} M params")

    res = layer.step(x)
    print(f"\n{args.tokens} tokens -> {res.num_assignments} assignments "
          f"({args.top_k} per token), {int((res.assignment_counts > 0).sum())} experts active")
    for stage, share in res.timings.shares().items():
        print(f"  {stage:<12} {share:>6.1%}")
    print(f"  slowest stage: {res.timings.slowest_stage()}")

    sweep_batch_shape(layer, args.hidden, args.seed)
    sweep_kernel_path(layer, x)
    sweep_placement(layer, x, args.hidden)
    sweep_memory()
    sweep_topk(layer, x, args.top_k)

    print("\n== Diagnosis for the measured step ==")
    for d in diagnose(res.timings, res.gemm):
        print(f"  {d.symptom}\n    measure: {d.measurement}\n    cause:   {d.likely_cause}")
    print("\n" + format_table())


if __name__ == "__main__":
    main()
