"""A small paged KV-cache manager for learning and experiments.

The manager stores metadata only; it does not run a Transformer or allocate
GPU tensors. Physical block IDs stand in for locations in a preallocated KV
pool, while each request owns a logical-to-physical block table.
"""

from collections import OrderedDict
from math import ceil


def blocks_needed(token_count: int, block_size: int) -> int:
    """Return the number of blocks needed for ``token_count`` positions."""

    if token_count < 0:
        raise ValueError("token_count must be non-negative")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    # A 5-token sequence with 4 slots per block needs 2 blocks.
    return ceil(token_count / block_size)


def locate_token(token_position: int, block_size: int, block_table: list[int]) -> tuple[int, int, int]:
    """Resolve a logical token position through a request's block table."""

    if token_position < 0:
        raise ValueError("token_position must be non-negative")
    # The request sees a continuous logical sequence. The pool is physical.
    logical = token_position // block_size
    offset = token_position % block_size
    if logical >= len(block_table):
        raise IndexError("token is outside the block table")
    return logical, block_table[logical], offset


class PagedKVCache:
    """Bookkeep a shared pool of fixed-size KV-cache blocks.

    Complete blocks receive prefix signatures and may be shared by requests.
    Partial blocks are request-private until they become complete. A zero
    reference count makes a block available for prefix reuse or eviction.

    This first Batash version stores metadata only. In a tensor-backed
    version, these two arrays would be the actual cache values:

        k_pool[physical_block, kv_head, slot, head_dim]
        v_pool[physical_block, kv_head, slot, head_dim]

    The block tables below would then tell an attention kernel where to read
    those K/V vectors.
    """

    def __init__(self, num_blocks: int = 8, block_size: int = 4):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.block_tables: dict[str, list[int]] = {}
        self.lengths: dict[str, int] = {}
        # These IDs describe locations in a future physical K/V tensor pool;
        # they are not K/V values themselves.
        self.ref_counts = {block_id: 0 for block_id in range(num_blocks)}
        self.block_signatures: dict[int, tuple[int, ...]] = {}
        self.signatures: dict[tuple[int, ...], int] = {}
        self.available = OrderedDict((block_id, None) for block_id in range(num_blocks))

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self.available)

    @property
    def free_blocks(self) -> list[int]:
        return list(self.available)

    def _take_block(self) -> int:
        if not self.available:
            raise RuntimeError("NO_AVAILABLE_KV_BLOCKS")
        # The oldest available block is either unused or an inactive cached
        # prefix. Taking a cached block is the educational eviction step.
        block_id, old_signature = self.available.popitem(last=False)
        if old_signature is not None:
            self.signatures.pop(old_signature, None)
            self.block_signatures.pop(block_id, None)
        self.ref_counts[block_id] = 1
        return block_id

    def _bind_signature(self, block_id: int, signature: tuple[int, ...]) -> None:
        old_signature = self.block_signatures.get(block_id)
        if old_signature is not None and old_signature != signature:
            self.signatures.pop(old_signature, None)
        self.block_signatures[block_id] = signature
        self.signatures[signature] = block_id

    def _new_block(self, signature: tuple[int, ...] | None = None) -> int:
        block_id = self._take_block()
        if signature is not None:
            self._bind_signature(block_id, signature)
        return block_id

    def _append_request_block(self, request_id: str, signature: tuple[int, ...] | None) -> int:
        if signature is not None and signature in self.signatures:
            # Another request already computed this exact full prefix. Share
            # its physical block instead of recomputing and reallocating it.
            block_id = self.signatures[signature]
            # A cached block is no longer available while this request uses it.
            self.available.pop(block_id, None)
            self.ref_counts[block_id] += 1
        else:
            # No matching prefix exists, so reserve a new physical location.
            block_id = self._new_block(signature)
        self.block_tables[request_id].append(block_id)
        return block_id

    def acquire(self, request_id: str, tokens: list[int]) -> list[int]:
        """Acquire blocks for a request's known token history.

        Full-prefix blocks are shared when possible. The final partial block,
        if any, is private because it is not yet a complete cacheable prefix.
        """

        if request_id in self.block_tables:
            raise KeyError(f"request already exists: {request_id}")
        self.block_tables[request_id] = []
        self.lengths[request_id] = len(tokens)
        full_blocks = len(tokens) // self.block_size
        for block_index in range(full_blocks):
            # Only complete blocks can be safely identified and reused by
            # their prefix signature.
            end = (block_index + 1) * self.block_size
            self._append_request_block(request_id, tuple(tokens[:end]))
        if len(tokens) % self.block_size:
            # The final partial block is private because future tokens may
            # still change the completed prefix represented by this block.
            self._append_request_block(request_id, None)
        return list(self.block_tables[request_id])

    def extend(self, request_id: str, tokens: list[int]) -> None:
        """Grow a request's cache table to cover ``tokens`` positions."""

        if request_id not in self.block_tables:
            raise KeyError(request_id)
        if len(tokens) < self.lengths[request_id]:
            raise ValueError("tokens cannot shrink an active cache entry")
        old_length = self.lengths[request_id]
        old_blocks = len(self.block_tables[request_id])
        new_blocks = blocks_needed(len(tokens), self.block_size)
        for block_index in range(old_blocks, new_blocks):
            end = (block_index + 1) * self.block_size
            signature = tuple(tokens[:end]) if end <= len(tokens) else None
            # Allocate only when the sequence crosses into a new block.
            self._append_request_block(request_id, signature)
        self.lengths[request_id] = len(tokens)
        # A formerly partial final block becomes reusable once it fills.
        if old_length and old_length % self.block_size == 0:
            return
        completed = old_length // self.block_size
        if completed < len(self.block_tables[request_id]) and len(tokens) >= (completed + 1) * self.block_size:
            block_id = self.block_tables[request_id][completed]
            self._bind_signature(block_id, tuple(tokens[: (completed + 1) * self.block_size]))

    def release(self, request_id: str) -> list[int]:
        """Release references while retaining complete prefixes for reuse."""

        if request_id not in self.block_tables:
            raise KeyError(request_id)
        released = self.block_tables.pop(request_id)
        self.lengths.pop(request_id)
        for block_id in released:
            # A block with references can never be overwritten. Once its last
            # owner releases it, it becomes a reuse/eviction candidate.
            self.ref_counts[block_id] -= 1
            if self.ref_counts[block_id] == 0:
                self.available[block_id] = self.block_signatures.get(block_id)
        return released

    def table(self, request_id: str) -> list[int]:
        """Return a copy of the request's logical-to-physical block table."""

        return list(self.block_tables[request_id])

    def matching_prefix_length(self, tokens: list[int]) -> int:
        """Return reusable complete-prefix positions for ``tokens``."""

        matched = 0
        for end in range(self.block_size, len(tokens) + 1, self.block_size):
            # Later blocks depend on the preceding context, so stop at the
            # first mismatch instead of searching for isolated local matches.
            if tuple(tokens[:end]) not in self.signatures:
                break
            matched = end
        return matched

    def snapshot(self) -> dict[str, object]:
        """Return compact state useful for demos and tests."""

        return {
            "tables": {key: list(value) for key, value in self.block_tables.items()},
            "lengths": dict(self.lengths),
            "references": dict(self.ref_counts),
            "available": list(self.available),
            "cached_prefixes": len(self.signatures),
        }
