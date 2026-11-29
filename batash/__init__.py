"""Batash: a tiny, inspectable vLLM-shaped learning engine.

Batash is intentionally model-free. It focuses on the CPU-side control plane
from modules 18–20: schedule work, map logical KV blocks to physical blocks,
reuse completed prefixes, and release cache state when a request finishes.
"""

from .cache import PagedKVCache
from .engine import BatashEngine, Request, StepResult

__all__ = ["BatashEngine", "PagedKVCache", "Request", "StepResult"]
