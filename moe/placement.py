"""Expert placement, network topology, and communication accounting.

Expert parallelism keeps expert weights on their assigned GPUs and moves token
activations instead. Whether that traffic is cheap or expensive depends on
*where* each expert lives: a cross-server hop usually costs far more than one
inside an NVLink domain.

Placement changes physical destinations only. It never changes which logical
experts the router picked.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .dispatch import Assignments


@dataclass(frozen=True)
class Topology:
    """A flat cluster description: GPUs grouped into nodes (servers).

    ``intra_node_gb_s`` models an in-server fabric (NVLink / NVSwitch);
    ``inter_node_gb_s`` models a cross-server one (InfiniBand or Ethernet).
    """

    num_nodes: int
    gpus_per_node: int
    intra_node_gb_s: float = 400.0
    inter_node_gb_s: float = 50.0
    link_latency_us: float = 5.0

    @property
    def num_gpus(self) -> int:
        return self.num_nodes * self.gpus_per_node

    def node_of(self, gpu: int) -> int:
        return gpu // self.gpus_per_node

    def domain(self, src_gpu: int, dst_gpu: int) -> str:
        """Which communication domain a transfer falls into."""
        if src_gpu == dst_gpu:
            return "local"
        return "intra_node" if self.node_of(src_gpu) == self.node_of(dst_gpu) else "inter_node"

    def bandwidth_gb_s(self, domain: str) -> float:
        return {"local": float("inf"), "intra_node": self.intra_node_gb_s,
                "inter_node": self.inter_node_gb_s}[domain]


@dataclass
class Placement:
    """Which GPU holds each logical expert, with optional replication.

    A logical expert may have several physical replicas. The router still picks
    the logical expert; the runtime sends its assignments to an available copy.
    Replication costs GPU memory, which is memory the KV cache no longer has.
    """

    num_experts: int
    topology: Topology
    expert_to_gpus: dict[int, list[int]] = field(default_factory=dict)

    @classmethod
    def round_robin(cls, num_experts: int, topology: Topology) -> "Placement":
        """Spread experts evenly. Balances compute, ignores link cost."""
        mapping = {e: [e % topology.num_gpus] for e in range(num_experts)}
        return cls(num_experts=num_experts, topology=topology, expert_to_gpus=mapping)

    @classmethod
    def blocked(cls, num_experts: int, topology: Topology) -> "Placement":
        """Contiguous expert ranges per GPU. Keeps neighbouring experts close."""
        per_gpu = int(np.ceil(num_experts / topology.num_gpus))
        mapping = {e: [min(e // per_gpu, topology.num_gpus - 1)] for e in range(num_experts)}
        return cls(num_experts=num_experts, topology=topology, expert_to_gpus=mapping)

    def replicate(self, expert_id: int, gpu: int) -> None:
        """Add a physical copy of one logical expert on another GPU."""
        gpus = self.expert_to_gpus.setdefault(expert_id, [])
        if gpu not in gpus:
            gpus.append(gpu)

    def replica_count(self, expert_id: int) -> int:
        return len(self.expert_to_gpus.get(expert_id, []))

    def choose_gpu(self, expert_id: int, source_gpu: int) -> int:
        """Pick a replica: prefer the source GPU, then its node, then anything.

        Preferring a local copy is the whole point of replication -- it converts
        a network transfer into no transfer at all.
        """
        gpus = self.expert_to_gpus[expert_id]
        if source_gpu in gpus:
            return source_gpu
        node = self.topology.node_of(source_gpu)
        same_node = [g for g in gpus if self.topology.node_of(g) == node]
        return same_node[0] if same_node else gpus[0]

    def extra_expert_memory_bytes(self, bytes_per_expert: float) -> float:
        """Memory spent on replicas beyond the first copy of each expert."""
        extra = sum(max(0, len(g) - 1) for g in self.expert_to_gpus.values())
        return extra * bytes_per_expert


@dataclass
class CommunicationAccounting:
    """Dispatch/combine byte and time accounting, split by domain.

    A single cluster-wide byte counter cannot tell cheap in-server movement from
    expensive cross-server movement, so everything here is per domain.
    """

    bytes_by_domain: dict[str, float]
    assignments_by_domain: dict[str, int]
    bytes_by_gpu_pair: dict[tuple[int, int], float]
    hot_expert_pairs: dict[tuple[int, int], int]
    topology: Topology

    @property
    def remote_bytes(self) -> float:
        return sum(v for k, v in self.bytes_by_domain.items() if k != "local")

    def transfer_time_s(self) -> float:
        """Rough serial transfer time. Bandwidth alone is not serving latency."""
        t = 0.0
        for domain, byte_count in self.bytes_by_domain.items():
            if domain == "local":
                continue
            bw = self.topology.bandwidth_gb_s(domain) * 1e9
            n_msgs = self.assignments_by_domain.get(domain, 0)
            t += byte_count / bw + n_msgs * self.topology.link_latency_us * 1e-6
        return t

    def summary(self) -> dict[str, float]:
        return {
            "local_bytes": self.bytes_by_domain.get("local", 0.0),
            "intra_node_bytes": self.bytes_by_domain.get("intra_node", 0.0),
            "inter_node_bytes": self.bytes_by_domain.get("inter_node", 0.0),
            "remote_bytes": self.remote_bytes,
            "transfer_time_s": self.transfer_time_s(),
        }


def dispatch_payload_upper_bound(num_tokens: int, top_k: int, hidden_size: int,
                                 bytes_per_value: float) -> float:
    """B(dispatch) = T x K x H x b.

    One full hidden vector per assignment. This is an upper bound taken *before*
    locality: assignments that stay on their own GPU consume no network
    bandwidth at all, so measured traffic is normally well below it. It also
    excludes metadata, padding, and protocol overhead, and says nothing about
    latency without topology and message-size measurements.
    """
    return float(num_tokens) * top_k * hidden_size * bytes_per_value


def account_communication(assignments: Assignments, token_home_gpu: np.ndarray,
                          placement: Placement, hidden_size: int,
                          bytes_per_value: float = 2.0,
                          metadata_bytes: float = 16.0,
                          count_combine_return: bool = True) -> CommunicationAccounting:
    """Walk every assignment and charge its bytes to the right domain.

    The network record is the token vector plus routing metadata identifying the
    token, destination expert, source GPU, and routing weight -- the destination
    needs those fields to return its result to the right place. Combine sends
    the expert result back, so the return direction is charged too.
    """
    topology = placement.topology
    by_domain: dict[str, float] = defaultdict(float)
    count_domain: dict[str, int] = defaultdict(int)
    by_pair: dict[tuple[int, int], float] = defaultdict(float)
    per_token_experts: dict[int, list[int]] = defaultdict(list)

    payload = hidden_size * bytes_per_value + metadata_bytes
    for token, expert in zip(assignments.token_id, assignments.expert_id):
        src = int(token_home_gpu[token])
        dst = placement.choose_gpu(int(expert), src)
        domain = topology.domain(src, dst)
        cost = payload * (2.0 if (count_combine_return and domain != "local") else 1.0)
        by_domain[domain] += cost
        count_domain[domain] += 1
        if domain != "local":
            by_pair[(src, dst)] += cost
        per_token_experts[int(token)].append(int(expert))

    # Expert pairs that keep appearing together are what placement can exploit;
    # expert popularity on its own cannot capture link cost.
    pairs: dict[tuple[int, int], int] = defaultdict(int)
    for experts in per_token_experts.values():
        uniq = sorted(set(experts))
        for i, a in enumerate(uniq):
            for b in uniq[i + 1:]:
                pairs[(a, b)] += 1

    return CommunicationAccounting(bytes_by_domain=dict(by_domain),
                                   assignments_by_domain=dict(count_domain),
                                   bytes_by_gpu_pair=dict(by_pair),
                                   hot_expert_pairs=dict(pairs), topology=topology)
