"""Batash: a tiny, inspectable vLLM-shaped learning engine.

Batash is intentionally model-free. It focuses on the CPU-side control plane
from modules 18–21: schedule work, map logical KV blocks to physical blocks,
reuse completed prefixes, release cache state, and continuously batch requests.
"""

from .cache import PagedKVCache
from .continuous import ContinuousBatchScheduler
from .engine import BatashEngine, StepResult
from .request import Request

__all__ = [
    "BatashEngine",
    "ContinuousBatchScheduler",
    "PagedKVCache",
    "Request",
    "StepResult",
]
