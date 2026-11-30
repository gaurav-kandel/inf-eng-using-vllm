"""Shared request state used by both Batash scheduling modes."""

from dataclasses import dataclass, field


@dataclass
class Request:
    """A request record shared by the basic and continuous engines."""

    request_id: str
    prompt_tokens: list[int]
    max_output: int
    arrival: int = 0
    priority: int = 0
    computed: int = 0
    generated: list[int] = field(default_factory=list)
    preempted: bool = False
    blocks: int = 0

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if self.arrival < 0 or self.max_output < 0:
            raise ValueError("arrival and max_output must be non-negative")

    @property
    def all_tokens(self) -> list[int]:
        return self.prompt_tokens + self.generated

    @property
    def total_known_tokens(self) -> int:
        return len(self.all_tokens)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_tokens)

    @property
    def known(self) -> int:
        """Alias used by the continuous-batching scheduler."""

        return self.total_known_tokens

    @property
    def pending(self) -> int:
        """Known positions that have not reached the model yet."""

        return self.known - self.computed

    @property
    def finished(self) -> bool:
        return len(self.generated) >= self.max_output
