"""The tiny schedule → execute → update loop used by Batash."""

from dataclasses import dataclass, field

from .cache import PagedKVCache


@dataclass
class Request:
    """A model-free request state record."""

    request_id: str
    prompt_tokens: list[int]
    max_output: int
    computed: int = 0
    generated: list[int] = field(default_factory=list)
    preempted: bool = False

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if self.max_output < 0:
            raise ValueError("max_output must be non-negative")

    @property
    def all_tokens(self) -> list[int]:
        return self.prompt_tokens + self.generated

    @property
    def total_known_tokens(self) -> int:
        return len(self.all_tokens)

    @property
    def finished(self) -> bool:
        return len(self.generated) >= self.max_output


@dataclass(frozen=True)
class StepResult:
    iteration: int
    plan: dict[str, int]
    outputs: dict[str, int]


def schedule(requests: list[Request], token_budget: int) -> dict[str, int]:
    """Give each request a fair, simple slice of known-but-uncomputed work."""

    if token_budget < 0:
        raise ValueError("token_budget must be non-negative")
    plan: dict[str, int] = {}
    remaining = token_budget
    for request in requests:
        # This toy scheduler is intentionally simple: walk requests in order
        # and spend the iteration budget on known, not-yet-computed tokens.
        if request.finished or request.preempted or remaining == 0:
            continue
        needed = request.total_known_tokens - request.computed
        if needed:
            count = min(needed, remaining)
            plan[request.request_id] = count
            remaining -= count
    return plan


class BatashEngine:
    """A tiny CPU-only inference engine that mirrors the notebook control flow."""

    def __init__(self, token_budget: int = 6, num_blocks: int = 8, block_size: int = 4):
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        self.token_budget = token_budget
        self.cache = PagedKVCache(num_blocks=num_blocks, block_size=block_size)
        self.requests: dict[str, Request] = {}
        self.iteration = 0

    def add_request(self, request_id: str, prompt_tokens: list[int], max_output: int) -> Request:
        request = Request(request_id, list(prompt_tokens), max_output)
        if request_id in self.requests:
            raise KeyError(f"request already exists: {request_id}")
        # Admission creates the request's initial logical-to-physical table.
        self.cache.acquire(request_id, request.prompt_tokens)
        self.requests[request_id] = request
        return request

    def step(self) -> StepResult:
        """Run one schedule → execute → update iteration."""

        self.iteration += 1
        plan = schedule(list(self.requests.values()), self.token_budget)
        outputs: dict[str, int] = {}
        for request_id, count in plan.items():
            request = self.requests[request_id]
            # A generated token is fed back on the next decode iteration. This
            # is when its KV slot becomes part of the cache's known history.
            if request.computed >= len(request.prompt_tokens) and request.computed < request.total_known_tokens:
                # The previous iteration selected a token. Feeding it back
                # now is the decode step that makes its KV state cacheable.
                self.cache.extend(request_id, request.all_tokens)
            request.computed += count
            if request.computed == request.total_known_tokens and not request.finished:
                # A real model would sample logits here. Batash uses a stable
                # fake ID so the control flow can be studied without a model.
                token_id = 1000 + len(request.generated)
                request.generated.append(token_id)
                outputs[request_id] = token_id
        return StepResult(self.iteration, plan, outputs)

    def run(self, max_steps: int = 100) -> list[StepResult]:
        """Run until all requests finish or ``max_steps`` is reached."""

        results = []
        for _ in range(max_steps):
            result = self.step()
            if not result.plan:
                break
            results.append(result)
            if all(request.finished for request in self.requests.values()):
                break
        return results

    def preempt(self, request_id: str) -> list[int]:
        """Release GPU-side cache references but retain token history."""

        request = self.requests[request_id]
        request.preempted = True
        # The token history stays on the CPU; only the reusable GPU-side KV
        # references are dropped, matching recompute-style preemption.
        return self.cache.release(request_id)

    def resume(self, request_id: str) -> None:
        """Rebuild cache metadata from retained token history after preemption."""

        request = self.requests[request_id]
        if not request.preempted:
            raise ValueError(f"request is not preempted: {request_id}")
        # Re-admission may reuse any matching prefixes still present in the
        # pool and allocates fresh blocks for the rest.
        self.cache.acquire(request_id, request.all_tokens)
        request.preempted = False

    def state(self) -> dict[str, object]:
        return {
            "iteration": self.iteration,
            "requests": {
                request_id: {
                    "computed": request.computed,
                    "generated": list(request.generated),
                    "finished": request.finished,
                    "preempted": request.preempted,
                }
                for request_id, request in self.requests.items()
            },
            "cache": self.cache.snapshot(),
        }
