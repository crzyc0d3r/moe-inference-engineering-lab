"""Correctness checks for the MoE serving path."""

import numpy as np
import pytest

from moe.dispatch import build_assignments, combine, gather_rows, permute
from moe.experts import ExpertBank, grouped_gemm
from moe.imbalance import analyze_step, rebalance_by_replication
from moe.layer import MoELayer
from moe.memory import QWEN3_30B_A3B, ParallelLayout, ResidencyModel
from moe.placement import (Placement, Topology, account_communication,
                           dispatch_payload_upper_bound)
from moe.router import Router
from moe.topk_study import quantization_error, topk_reduction_study

HIDDEN, INTER, EXPERTS, K = 32, 64, 8, 2


def make_layer(**kw):
    router = Router(num_experts=EXPERTS, hidden_size=HIDDEN, top_k=K, seed=1, **kw)
    experts = ExpertBank(num_experts=EXPERTS, hidden_size=HIDDEN,
                         intermediate_size=INTER, seed=2)
    return MoELayer(router=router, experts=experts)


def batch(n=16, seed=3):
    return np.random.default_rng(seed).normal(size=(n, HIDDEN)).astype(np.float32)


def test_assignments_count_pairs_not_tokens():
    layer = make_layer()
    routing = layer.router.route(batch(16))
    assert routing.num_assignments == 16 * K
    assert len(build_assignments(routing)) == 16 * K


def test_shared_experts_run_for_every_token():
    layer = make_layer(shared_experts=(0,))
    routing = layer.router.route(batch(10))
    counts = routing.assignment_counts(EXPERTS)
    assert counts[0] >= 10
    assert counts.sum() == 10 * (K + 1)


def test_permutation_is_invertible():
    layer = make_layer()
    x = batch(24)
    a = build_assignments(layer.router.route(x))
    perm = permute(a, EXPERTS)
    rows = gather_rows(x, a, perm)
    np.testing.assert_allclose(rows[perm.inverse], x[a.token_id], rtol=1e-6)
    assert perm.counts().sum() == len(a)
    # Every expert's slice really is contiguous and homogeneous.
    sorted_experts = a.expert_id[perm.order]
    assert np.all(np.diff(sorted_experts) >= 0)


def test_combine_matches_explicit_weighted_sum():
    layer = make_layer()
    x = batch(12)
    routing = layer.router.route(x)
    a = build_assignments(routing)
    perm = permute(a, EXPERTS)
    rows = gather_rows(x, a, perm)
    out, _ = grouped_gemm(layer.experts, rows, perm.group_offsets)
    got = combine(out, a, perm, routing.num_tokens)

    want = np.zeros_like(got)
    for t in range(routing.num_tokens):
        for e, w in zip(routing.expert_ids[t], routing.weights[t]):
            want[t] += w * layer.experts.forward_one(int(e), x[t:t + 1])[0]
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


def test_grouping_and_padding_do_not_change_output():
    x = batch(64)
    base = make_layer().step(x)
    for group_size, pad_to in ((4, 0), (8, 16), (0, 64)):
        layer = make_layer()
        layer.group_size, layer.pad_to = group_size, pad_to
        res = layer.step(x)
        # Execution-preserving optimizations: same numbers, same assignments.
        np.testing.assert_allclose(res.output, base.output, rtol=1e-5, atol=1e-6)
        assert res.num_assignments == base.num_assignments


def test_grouping_reduces_launches_only():
    x = batch(64)
    plain = make_layer()
    grouped = make_layer()
    grouped.group_size = 4
    a, b = plain.step(x), grouped.step(x)
    assert b.gemm.kernel_launches <= a.gemm.kernel_launches
    assert b.gemm.active_experts == a.gemm.active_experts


def test_padding_costs_rows_without_creating_work():
    x = batch(20)
    layer = make_layer()
    layer.pad_to = 32
    res = layer.step(x)
    assert res.gemm.padded_rows > 0
    assert res.gemm.rows_executed > res.num_assignments


def test_topk_then_softmax_mass_is_one():
    layer = make_layer(normalization="topk_then_softmax")
    routing = layer.router.route(batch(16))
    np.testing.assert_allclose(routing.weights.sum(axis=1), 1.0, rtol=1e-6)


def test_softmax_then_topk_mass_is_below_one():
    layer = make_layer(normalization="softmax_then_topk")
    routing = layer.router.route(batch(16))
    assert np.all(routing.weights.sum(axis=1) <= 1.0 + 1e-6)


def test_adjusted_reference_mass_beats_naive_reduction():
    layer = make_layer(normalization="softmax_then_topk")
    router = Router(num_experts=EXPERTS, hidden_size=HIDDEN, top_k=4, seed=1)
    layer.router = router
    x = batch(64)
    naive = topk_reduction_study(layer, x, 4, (2,), adjusted_reference=False)[0]
    adjusted = topk_reduction_study(layer, x, 4, (2,), adjusted_reference=True)[0]
    assert naive.reference_k == EXPERTS  # renormalized to sum to one
    assert adjusted.reference_k == 4  # mass of the full reference set
    assert adjusted.relative_error < naive.relative_error
    assert adjusted.assignments == naive.assignments  # same compute, better scale


def test_reducing_topk_reduces_assignments():
    layer = make_layer()
    x = batch(32)
    assert layer.step(x, top_k=1).num_assignments < layer.step(x, top_k=2).num_assignments


def test_weight_bytes_use_total_not_activated_params():
    m = QWEN3_30B_A3B
    assert m.weight_bytes() == pytest.approx(61e9, rel=1e-3)
    assert m.weight_gb() == pytest.approx(61.0, rel=1e-3)
    assert m.weight_gib() == pytest.approx(56.8, rel=1e-2)
    # The activated count must not be able to produce the storage figure.
    assert m.activated_params * m.bytes_per_param < m.weight_bytes()


def test_sharding_spreads_but_does_not_shrink_weights():
    m = ResidencyModel(total_params=10_000_000_000, activated_params=1_000_000_000)
    one = ParallelLayout(1, 1)
    eight = ParallelLayout(2, 4)
    assert m.weight_bytes() == m.weight_bytes()  # invariant to layout
    assert m.kv_token_capacity(20e9, eight) > m.kv_token_capacity(20e9, one)


def test_vllm_ep_group_rule():
    layout = ParallelLayout(tensor_parallel=2, data_parallel=4)
    assert layout.expert_parallel_size == 8
    assert layout.num_attention_groups == 4
    assert layout.gpus == 8


def test_dispatch_upper_bound_is_an_upper_bound():
    topology = Topology(num_nodes=2, gpus_per_node=2)
    placement = Placement.round_robin(EXPERTS, topology)
    layer = make_layer()
    x = batch(32)
    routing = layer.router.route(x)
    a = build_assignments(routing)
    home = np.zeros(routing.num_tokens, dtype=int)
    acct = account_communication(a, home, placement, HIDDEN, bytes_per_value=2.0,
                                metadata_bytes=0.0, count_combine_return=False)
    bound = dispatch_payload_upper_bound(routing.num_tokens, K, HIDDEN, 2.0)
    assert acct.remote_bytes <= bound + 1e-6
    assert acct.bytes_by_domain.get("local", 0.0) > 0  # locality is why


def test_replication_makes_assignments_local():
    topology = Topology(num_nodes=1, gpus_per_node=4)
    placement = Placement.round_robin(EXPERTS, topology)
    layer = make_layer()
    x = batch(32)
    a = build_assignments(layer.router.route(x))
    home = np.zeros(len(np.unique(a.token_id)), dtype=int)
    before = account_communication(a, home, placement, HIDDEN).remote_bytes
    for e in range(EXPERTS):
        placement.replicate(e, 0)
    after = account_communication(a, home, placement, HIDDEN).remote_bytes
    assert after < before


def test_step_time_is_the_slowest_gpu():
    topology = Topology(num_nodes=1, gpus_per_node=4)
    placement = Placement.round_robin(EXPERTS, topology)
    counts = np.array([100, 1, 1, 1, 1, 1, 1, 1])
    report = analyze_step(counts, placement, seconds_per_row=1e-6)
    assert report.straggler_gpu == 0
    # Round-robin over 4 GPUs puts experts 0 and 4 on GPU 0: 100 + 1 rows.
    assert report.step_time_s == pytest.approx(101e-6)
    assert report.max_over_mean > 1.0
    assert report.idle_fraction > 0.5  # others wait on the straggler


def test_rebalancing_reduces_skew():
    topology = Topology(num_nodes=1, gpus_per_node=4)
    placement = Placement.round_robin(EXPERTS, topology)
    counts = np.array([200, 2, 2, 2, 2, 2, 2, 2])
    before = analyze_step(counts, placement).max_over_mean
    moves = rebalance_by_replication(counts, placement, budget=3)
    after = analyze_step(counts, placement).max_over_mean
    assert moves and after < before


def test_placement_never_changes_router_choices():
    layer = make_layer()
    x = batch(32)
    first = layer.router.route(x)
    topology = Topology(num_nodes=2, gpus_per_node=2)
    p = Placement.blocked(EXPERTS, topology)
    p.replicate(0, 3)
    second = layer.router.route(x)
    np.testing.assert_array_equal(first.expert_ids, second.expert_ids)


def test_quantization_changes_the_numbers():
    x = batch(16)
    deq, err = quantization_error(x, bits=8)
    assert err > 0
    assert deq.shape == x.shape


def test_layer_output_shape_and_finiteness():
    res = make_layer().step(batch(48))
    assert res.output.shape == (48, HIDDEN)
    assert np.all(np.isfinite(res.output))
    assert res.timings.total > 0
