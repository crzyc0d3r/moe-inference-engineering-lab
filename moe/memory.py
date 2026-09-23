"""Weight residency and runtime memory: what the deployment must actually hold.

Three parameter counts must be kept apart:

* **Total** describes the checkpoint.
* **Activated** estimates one token's executed path.
* **Resident** is what the serving system currently keeps available.

Activated parameters never determine stored weight bytes. Replacing the total
count with the activated count in a capacity estimate is the single most common
MoE sizing error.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParallelLayout:
    """Tensor / expert / data parallel sizes for one deployment.

    Each layout divides a different kind of work and pays a different cost:
    tensor parallelism communicates inside each matrix operation, expert
    parallelism moves routed activations, and data parallelism spends memory on
    replicated components.
    """

    tensor_parallel: int = 1
    data_parallel: int = 1

    @property
    def expert_parallel_size(self) -> int:
        """vLLM's rule with expert parallelism on: EP group = TP size x DP size."""
        return self.tensor_parallel * self.data_parallel

    @property
    def num_attention_groups(self) -> int:
        """Attention uses tensor parallelism within each data-parallel group."""
        return self.data_parallel

    @property
    def gpus(self) -> int:
        return self.tensor_parallel * self.data_parallel

    def describe(self) -> str:
        return (f"TP={self.tensor_parallel}, DP={self.data_parallel} -> "
                f"{self.num_attention_groups} attention groups of "
                f"{self.tensor_parallel} rank(s), EP group of "
                f"{self.expert_parallel_size} rank(s)")


@dataclass
class ResidencyModel:
    """Weight and KV-cache capacity for a fully resident MoE deployment.

    ``total_params`` is the checkpoint count. ``activated_params`` is recorded
    only so the two can be reported side by side; it is deliberately never used
    in a byte calculation.
    """

    total_params: int
    activated_params: int
    bytes_per_param: float = 2.0
    num_layers: int = 48
    hidden_size: int = 2048
    kv_heads: int = 4
    head_dim: int = 128
    kv_bytes_per_value: float = 2.0

    def weight_bytes(self) -> float:
        """B(weights) = P x B(stored). Weights only -- nothing else."""
        return self.total_params * self.bytes_per_param

    def weight_gb(self) -> float:
        """Decimal gigabytes: bytes divided by one billion."""
        return self.weight_bytes() / 1e9

    def weight_gib(self) -> float:
        """Binary gibibytes, which is what most tooling reports."""
        return self.weight_bytes() / (1024 ** 3)

    def kv_bytes_per_token(self) -> float:
        """Key and value state for one token across every layer."""
        return 2 * self.num_layers * self.kv_heads * self.head_dim * self.kv_bytes_per_value

    def kv_bytes(self, sequences: int, tokens_per_sequence: int) -> float:
        return sequences * tokens_per_sequence * self.kv_bytes_per_token()

    def kv_token_capacity(self, gpu_memory_bytes: float, layout: ParallelLayout,
                          overhead_fraction: float = 0.10) -> float:
        """Tokens of KV cache that fit after weights and reserved space.

        Sharding spreads weights across GPUs but does not shrink the checkpoint.
        Allocator reservations, temporary activations, and communication buffers
        are folded into ``overhead_fraction``; they are real and are not part of
        the weight estimate.
        """
        total = gpu_memory_bytes * layout.gpus
        usable = total * (1.0 - overhead_fraction)
        free = usable - self.weight_bytes()
        return max(0.0, free) / self.kv_bytes_per_token()

    def fits(self, gpu_memory_bytes: float, layout: ParallelLayout,
             overhead_fraction: float = 0.10) -> bool:
        usable = gpu_memory_bytes * layout.gpus * (1.0 - overhead_fraction)
        return self.weight_bytes() <= usable

    def min_gpus(self, gpu_memory_bytes: float, overhead_fraction: float = 0.10) -> int:
        """Smallest GPU count whose combined usable memory holds the weights.

        There is no GPU count implied by a parameter count alone: precision,
        sharding, reserved memory, and KV capacity all move this answer.
        """
        per_gpu = gpu_memory_bytes * (1.0 - overhead_fraction)
        n = 1
        while n * per_gpu < self.weight_bytes():
            n += 1
        return n

    def report(self) -> dict[str, float]:
        return {
            "total_params": float(self.total_params),
            "activated_params": float(self.activated_params),
            "weight_gb_decimal": self.weight_gb(),
            "weight_gib_binary": self.weight_gib(),
            "kv_bytes_per_token": self.kv_bytes_per_token(),
        }


QWEN3_30B_A3B = ResidencyModel(
    total_params=30_500_000_000,
    activated_params=3_300_000_000,
    bytes_per_param=2.0,
    num_layers=48,
)
"""A published MoE model card used as a worked example: 30.5B total, 3.3B
activated, top-8 of 128 routed experts, 48 layers."""
