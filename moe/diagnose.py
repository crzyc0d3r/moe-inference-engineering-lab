"""Symptom-to-measurement mapping for MoE serving bottlenecks.

The rule behind all of it: a deployment must *store* model weights, *execute*
selected experts, and *move* routed activations. Measure those three
independently before changing the serving layout, and change one serving
decision at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

DIAGNOSTIC_TABLE: tuple[tuple[str, str, str], ...] = (
    ("High dispatch or combine time",
     "Bytes and message counts per communication domain",
     "Topology, expert placement locality, or message size"),
    ("One GPU persistently slow",
     "Per-step assignment counts per GPU and idle time",
     "Routing skew or an unlucky expert placement"),
    ("Expert GEMM dominates on prefill",
     "Rows per active expert and achieved matrix efficiency",
     "Genuine compute bound -- the healthy case"),
    ("Permutation rivals GEMM on decode",
     "Rows per active expert at the measured concurrency",
     "Batch too small: movement and launch cost dominate"),
    ("Many kernel launches, few rows each",
     "Launch count vs active expert count",
     "Grouped GEMM not enabled, or concurrency too low to group"),
    ("High memory use, low expert compute",
     "Resident weight bytes and remaining KV capacity",
     "Weight capacity problem -- shard, quantize, or add GPUs"),
    ("Throughput collapses as concurrency rises",
     "Remaining KV capacity per step",
     "KV cache pressure, not expert compute"),
    ("Decode stalls intermittently",
     "Expert offload transfer time and cache hit rate",
     "An offloaded expert is being fetched on the critical path"),
)


@dataclass
class Diagnosis:
    symptom: str
    measurement: str
    likely_cause: str


def diagnose(timings, gemm, comm_summary: dict[str, float] | None = None) -> list[Diagnosis]:
    """Turn one step's measurements into ranked next-measurement suggestions."""
    out: list[Diagnosis] = []
    shares = timings.shares()

    if shares.get("permutation", 0.0) + shares.get("combine", 0.0) > 0.4:
        out.append(Diagnosis(
            "Movement stages exceed 40% of layer time",
            "Rows per active expert; raise concurrency and re-measure",
            "Small matrices: row movement and launch cost dominate the GEMM"))
    if shares.get("expert_gemm", 0.0) > 0.6:
        out.append(Diagnosis(
            "Expert GEMM dominates",
            "Achieved matrix efficiency at this hidden width",
            "Compute bound -- optimize kernels or precision, not placement"))
    if gemm.active_experts and gemm.kernel_launches >= gemm.active_experts:
        out.append(Diagnosis(
            "One kernel launch per active expert",
            "Launch count with grouping enabled",
            "Grouped GEMM would pack this work into fewer launches"))
    if gemm.wasted_row_fraction > 0.25:
        out.append(Diagnosis(
            f"{gemm.wasted_row_fraction:.0%} of executed rows are padding",
            "Padding granularity vs the observed row-count distribution",
            "Fixed-shape padding is buying schedulability at real arithmetic cost"))
    if comm_summary and comm_summary.get("inter_node_bytes", 0.0) > comm_summary.get("intra_node_bytes", 0.0):
        out.append(Diagnosis(
            "More cross-server than in-server traffic",
            "Bytes per GPU pair and expert co-selection frequency",
            "Placement is scattering co-selected experts across servers"))

    if not out:
        out.append(Diagnosis("No single stage dominates",
                             "Repeat at higher concurrency and longer prompts",
                             "Balanced -- change one variable and re-measure"))
    return out


def format_table() -> str:
    rows = [("Symptom", "First measurement", "Likely cause")] + list(DIAGNOSTIC_TABLE)
    widths = [max(len(r[i]) for r in rows) for i in range(3)]
    line = "-+-".join("-" * w for w in widths)
    out = [" | ".join(rows[0][i].ljust(widths[i]) for i in range(3)), line]
    out += [" | ".join(r[i].ljust(widths[i]) for i in range(3)) for r in rows[1:]]
    return "\n".join(out)
