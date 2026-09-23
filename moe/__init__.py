"""A from-scratch, NumPy-only simulator of the Mixture-of-Experts inference path."""

from .router import Router, RoutingResult
from .experts import ExpertBank
from .layer import MoELayer, StageTimings
from .placement import Topology, Placement, CommunicationAccounting
from .memory import ResidencyModel, ParallelLayout
from .imbalance import ImbalanceReport, analyze_step
from .topk_study import topk_reduction_study

__all__ = [
    "Router",
    "RoutingResult",
    "ExpertBank",
    "MoELayer",
    "StageTimings",
    "Topology",
    "Placement",
    "CommunicationAccounting",
    "ResidencyModel",
    "ParallelLayout",
    "ImbalanceReport",
    "analyze_step",
    "topk_reduction_study",
]
