"""Continuous batching for Batash.

This is the Module 21 scheduler lab in package form. It models request
arrival, waiting/running queues, pending-token accounting, a token budget,
KV-block capacity, and completion. It deliberately does not run a model.
"""

from math import ceil

from .request import Request


class ContinuousBatchScheduler:
    """A small FCFS-style continuous-batching scheduler.

    ``token_budget`` limits work in one iteration. ``num_blocks`` limits
    persistent KV capacity. ``max_num_seqs`` limits how many requests can be
    active at once. These are independent constraints.
    """

    def __init__(self, token_budget: int = 6, num_blocks: int = 4,
                 block_size: int = 4, max_num_seqs: int = 3):
        if token_budget <= 0 or num_blocks <= 0 or block_size <= 0 or max_num_seqs <= 0:
            raise ValueError("scheduler limits must be positive")
        self.token_budget = token_budget
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_num_seqs = max_num_seqs
        self.free_blocks = num_blocks
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.completed: list[Request] = []
        self.last_outputs: dict[str, int] = {}

    def add_request(self, request: Request) -> None:
        """Place a newly arrived request in the waiting queue."""

        if any(r.request_id == request.request_id for r in self.waiting + self.running):
            raise KeyError(f"request already exists: {request.request_id}")
        self.waiting.append(request)

    def admit(self, current_time: int) -> None:
        """Admit arrived requests until the concurrent-sequence limit is full."""

        # FCFS is enough to make queue movement visible; production policies
        # can use priority, deadlines, or more detailed admission rules.
        while self.waiting and len(self.running) < self.max_num_seqs:
            if self.waiting[0].arrival > current_time:
                break
            self.running.append(self.waiting.pop(0))

    def schedule(self, current_time: int = 0) -> dict[str, int]:
        """Create one execution plan without advancing request state."""

        self.admit(current_time)
        budget = self.token_budget
        plan: dict[str, int] = {}
        for request in self.running:
            if budget <= 0:
                break

            # Capacity already owned by this request plus currently free
            # blocks determines how much pending work can fit.
            owned_capacity = request.blocks * self.block_size - request.computed
            memory_limit = owned_capacity + self.free_blocks * self.block_size
            count = min(request.pending, budget, memory_limit)
            if count <= 0:
                continue

            needed_blocks = ceil((request.computed + count) / self.block_size)
            additional_blocks = max(0, needed_blocks - request.blocks)
            if additional_blocks > self.free_blocks:
                # KV capacity, rather than token budget, is the bottleneck.
                additional_blocks = self.free_blocks
                count = min(
                    count,
                    max(0, additional_blocks * self.block_size - owned_capacity),
                )
                needed_blocks = request.blocks + additional_blocks
            if count <= 0:
                continue

            self.free_blocks -= max(0, needed_blocks - request.blocks)
            request.blocks = needed_blocks
            plan[request.request_id] = count
            budget -= count
        return plan

    def execute(self, plan: dict[str, int]) -> list[str]:
        """Apply a plan as a mock model runner and release finished requests."""

        completed_ids: list[str] = []
        self.last_outputs = {}
        for request in list(self.running):
            count = plan.get(request.request_id, 0)
            request.computed += count
            if request.computed >= request.known and not request.finished:
                # A real runner would sample logits. A deterministic fake ID
                # keeps the known-versus-computed transition inspectable.
                request.generated.append(request.prompt_len + len(request.generated))
                self.last_outputs[request.request_id] = request.generated[-1]
            if request.finished:
                self.free_blocks += request.blocks
                request.blocks = 0
                self.running.remove(request)
                self.completed.append(request)
                completed_ids.append(request.request_id)
        return completed_ids

    def step(self, current_time: int) -> tuple[dict[str, int], list[str]]:
        """Admit, schedule, and execute one continuous-batching iteration."""

        plan = self.schedule(current_time)
        completed = self.execute(plan)
        return plan, completed

    def snapshot(self) -> dict[str, dict[str, int]]:
        """Expose queue state for teaching, debugging, and notebook-style use."""

        requests = self.running + self.waiting
        return {
            request.request_id: {
                "computed": request.computed,
                "known": request.known,
                "pending": request.pending,
                "generated": len(request.generated),
                "blocks": request.blocks,
            }
            for request in requests
        }
