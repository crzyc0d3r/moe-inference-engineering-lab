# MoE Inference Engineering Lab

A from-scratch, NumPy-only simulator of the **Mixture-of-Experts serving path** — the part
of an MoE deployment that sits between "the router picked some experts" and "the tokens got
their activations back."

A dense transformer runs the same feed-forward network for every token: batching changes the
shape of the input matrix, never which weights execute. An MoE layer replaces that one FFN
with many experts and a router that picks a few per token. That saves expert *computation*,
but it does not tell the serving system which experts the **next** token will want — so the
deployment must still hold every selectable expert, group tokens into per-expert matrices,
move activations between GPUs, and absorb whatever load skew the router produces.

Most of the interesting engineering lives in that gap, and most of it is invisible if you
only measure one number called "MoE time." This lab makes each piece explicit and runnable:

- **routing → dispatch → grouped GEMM → combine**, timed stage by stage
- **residency math** (`B(weights) = P × B(stored)`), kept strictly separate from activated params
- **dispatch payload accounting** (`B(dispatch) = T × K × H × b`) split by communication domain
- **placement, replication, and the rank-level tail** that one hot expert creates
- **the correctness boundary**: which optimizations preserve the model's output and which quietly change it

Everything is pure NumPy. There is no GPU, no CUDA, and no trained checkpoint — the point is
to make the *structure* of the problem executable and testable, not to benchmark hardware.

## Why the three quantities must stay separate

MoE inference becomes tractable to diagnose once you stop conflating three different things:

| Quantity | What it describes | What it decides |
| --- | --- | --- |
| **Total parameters** | the checkpoint | weight storage bytes |
| **Activated parameters** | one token's executed path | expert FLOPs per token |
| **Resident parameters** | weights currently available to the server | whether the deployment fits |

A published model card reporting 30.5B total and 3.3B activated parameters still needs
**~61 GB** of weight memory at two bytes per parameter. Substituting the activated count
gives 6.6 GB and is the single most common MoE sizing error; `moe/memory.py` is written so
that the activated count is recorded for reporting and never enters a byte calculation.

## The serving path

```mermaid
flowchart TD
    X["Token batch<br/>(T, hidden)"] --> R["Router<br/>score every eligible expert"]
    R --> TK["Top-k<br/>keep indices + routing weights"]
    TK --> A["Assignments<br/>T x K rows, not T"]
    A --> P["Permutation<br/>sort rows into expert order<br/>record inverse mapping"]
    P --> G["Grouped GEMM<br/>one launch, several expert matrices<br/>optional fixed-size padding"]
    G --> C["Combine / unpermute<br/>inverse mapping, apply weights,<br/>sum per token ID"]
    C --> Y["Layer output<br/>(T, hidden)"]

    P -. "remote assignments" .-> NET["All-to-all dispatch<br/>token vector + routing metadata"]
    NET -. "results return" .-> C

    subgraph MEAS["Measured separately - one timer cannot find the slow stage"]
        R
        P
        G
        C
    end

    subgraph DIST["Multi-GPU concerns"]
        NET
        PL["Expert placement<br/>intra-node vs cross-node links"]
        IMB["Load imbalance<br/>slowest GPU sets step latency"]
    end
    PL --- NET
    IMB --- G
```

Three facts the diagram encodes, each of which the code enforces:

1. **Attention is not sparse.** The router controls only the expert branch. Sparse expert
   activation never makes the attention path sparse.
2. **An expert batch counts assignments, not source tokens.** With top-2 routing every token
   contributes two rows across the expert matrices.
3. **Combine needs the inverse mapping.** Permutation records it on the way out; combine
   walks it back rather than re-deriving anything from the router.

## Code map

| File | Responsibility |
| --- | --- |
| `moe/router.py` | `Router` scores all experts and keeps the top-k. Implements the three weight-normalization rules (`softmax_then_topk`, `topk_then_softmax`, `none`), shared experts that run for every token, and the `reference_k` hook used by the top-k reduction study. `RoutingResult.num_assignments` is where "assignments are not tokens" is made concrete. |
| `moe/dispatch.py` | The reversible plumbing. `build_assignments` flattens routing into `(token, expert, weight)` triples; `permute` sorts them into contiguous per-expert blocks and records the inverse mapping; `gather_rows` materializes the permuted matrix (one full hidden vector per assignment — the reason dispatch bytes scale with `T*K`); `combine` unpermutes, scales by routing weight, and sums per token ID. |
| `moe/experts.py` | `ExpertBank` holds `num_experts` independent SwiGLU MLPs. `grouped_gemm` executes the per-expert matrices and reports `GroupedGemmStats`: kernel launches, rows executed, and rows that were pure padding. Grouping changes only the launch count; padding buys fixed shapes with real arithmetic. |
| `moe/layer.py` | `MoELayer` wires router + dispatch + experts + combine into one step and returns `StageTimings` for routing, permutation, expert GEMM, and combine **separately**. `dense_reference` runs the equivalent dense FFN for comparison. |
| `moe/memory.py` | `ResidencyModel` implements `B(weights) = P * B(stored)`, KV bytes per token, KV token capacity after weights and reserved space, and minimum GPU count. `ParallelLayout` encodes the TP/EP/DP relationship (EP group = TP * DP, attention tensor-parallel *within* each data-parallel group). |
| `moe/placement.py` | `Topology` models nodes, in-server and cross-server link bandwidth. `Placement` maps logical experts to GPUs, supports replicas, and prefers a local copy when one exists. `account_communication` charges every assignment's bytes to `local` / `intra_node` / `inter_node` and records which **expert pairs** generate traffic. `dispatch_payload_upper_bound` is the `T * K * H * b` bound. |
| `moe/imbalance.py` | `analyze_step` attributes assignment counts to GPUs and derives step latency from the **slowest** GPU, plus idle time, skew ratio, and coefficient of variation. `rebalance_by_replication` greedily copies hot experts onto idle GPUs. |
| `moe/topk_study.py` | The correctness boundary. `topk_reduction_study` compares executing fewer experts — either renormalized to sum to one, or rescaled to carry the full reference set's normalization mass — against the model's own full-k output. `quantization_error` does the round-trip for activation quantization. |
| `moe/diagnose.py` | `diagnose` turns one step's measurements into ranked next-measurement suggestions; `DIAGNOSTIC_TABLE` maps common symptoms to the measurement that distinguishes them. |
| `demo.py` | The four-token, four-expert, top-2 worked example, end to end, asserting that dispatch+combine equals the direct weighted sum. Start here. |
| `benchmark.py` | The one-variable-at-a-time harness: batch-shape sweep, kernel path sweep, placement/communication sweep, residency table, top-k reduction study, and diagnosis. |
| `tests/test_moe.py` | 21 tests covering permutation invertibility, combine-equals-weighted-sum, grouping and padding being output-preserving, the residency arithmetic, the `T*K*H*b` bound actually bounding, replication reducing remote bytes, and the straggler setting step time. |

## Where the costs come from

**Dispatch and combine.** Every assignment sends a full hidden vector plus routing metadata
identifying the token, destination expert, source GPU, and routing weight — the destination
needs those fields to return its result to the right place. `T * K * H * b` is an upper bound
taken *before* locality: assignments that stay on their own GPU cost no bandwidth at all.
Real traffic depends on how many assignments are remote, which is exactly what placement
controls. Every MoE layer repeats this exchange, so a small per-layer delay accumulates.

**Placement.** Not every GPU link costs the same — an in-server fabric is typically far
faster than a cross-server one. Placement decides which GPU stores each expert and therefore
how often routing crosses the slow link. It changes *physical destinations only*: the router's
choices and the model's intended outputs are untouched. That is what separates placement from
a **routing constraint** like node-limited routing, which belongs to a model's trained
architecture and cannot be bolted on afterwards without changing which experts get selected.

**Imbalance.** If one expert draws half the assignments, its GPU runs a much larger matrix
while the others finish early and wait — and the layer cannot complete until every
contribution returns. Step latency is the slowest participating GPU, so average utilization
can look fine while the tail is terrible. Measure assignment counts and stage times
**per serving step, per GPU**; a balanced daily histogram hides exactly the thing you are
looking for. Replication helps, and costs GPU memory the KV cache then cannot use.

## The correctness boundary

Optimizations fall into two groups, and the lab keeps them apart on purpose:

- **Execution-preserving** — kernel fusion, grouped GEMM, placement, communication overlap.
  They change how the work is done. Tests assert the output is unchanged (floating-point
  tolerance aside) and the assignment count is identical.
- **Output-changing** — quantization changes stored or transmitted numbers; reducing top-k
  removes expert functions from the weighted sum entirely, and renormalizing the survivors
  changes the result again. These need quality testing on the target workload, not just a
  throughput number.

Reducing top-k is **not** a cheaper form of expert parallelism. Expert parallelism changes
*where* the selected computation runs; lower top-k changes *which* computation runs.

## Running it

```bash
pip install -r requirements.txt

python demo.py           # the four-token worked example, step by step
python benchmark.py      # full sweep: batch shape, kernel path, placement, memory, top-k
pytest tests/ -q         # 21 tests
```

`benchmark.py` accepts a larger configuration if you want more realistic shapes:

```bash
python benchmark.py --experts 128 --top-k 8 --hidden 2048 --intermediate 768 --tokens 512
```

### Reading the output honestly

Timings come from NumPy on a CPU, so the absolute numbers mean nothing about GPU serving.
The **hardware-independent** signals are the ones worth reading: rows per active expert,
assignment counts, kernel launch counts, padded-row fraction, bytes by communication domain,
and skew. Those are structural properties of the routing and the layout, and they behave the
same way on real hardware. The per-stage time *shares* are indicative of the shape of the
problem — small batches leaving each expert one or two rows — not a prediction of it.

## Validation order

The order matters, because measuring the wrong thing first sends you down a long detour:

1. Confirm weight and KV-cache capacity. (`moe/memory.py`)
2. Profile every stage of the MoE path separately. (`moe/layer.py`)
3. Measure assignment skew and bytes by communication domain. (`moe/imbalance.py`, `moe/placement.py`)
4. Compare placement, kernels, quantization, or top-k changes against the **same** request trace.

Keep those last experiments separate so that performance gains and model-quality changes stay
attributable to whichever one caused them.

## Further reading

- [vLLM expert parallel deployment guide](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment.html) — the TP/DP/EP group arrangement modeled in `ParallelLayout`
- [vLLM](https://github.com/vllm-project/vllm) — production reference for grouped expert execution and EP deployment
- [SGLang](https://github.com/sgl-project/sglang) — another serving engine with MoE expert-parallel support
- [DeepEP](https://github.com/deepseek-ai/DeepEP) — expert-parallel communication kernels with separate throughput and low-latency paths
- [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) — node-limited routing and shared expert isolation in a trained architecture
- [Megablocks](https://github.com/databricks/megablocks) — block-sparse grouped GEMM for MoE without token dropping

## License

MIT
