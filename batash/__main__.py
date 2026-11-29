"""Run the Batash learning demo with ``python -m batash``."""

from .continuous import ContinuousBatchScheduler
from .engine import BatashEngine, Request


def main() -> None:
    engine = BatashEngine(token_budget=6, num_blocks=8, block_size=4)
    engine.add_request("A", [10, 11, 12, 13, 20], max_output=3)
    engine.add_request("B", [10, 11, 12, 13, 99], max_output=2)

    print("Batash — tiny vLLM-shaped learning engine")
    print("logical block tables:", engine.cache.snapshot()["tables"])
    for result in engine.run():
        print(f"step={result.iteration} plan={result.plan} outputs={result.outputs}")
    print("final state:", engine.state())

    print("\nContinuous batching")
    continuous_engine = BatashEngine(
        token_budget=6,
        num_blocks=4,
        block_size=4,
        continuous_batching=True,
        max_num_seqs=3,
    )
    for request_id, prompt_len, max_output, arrival in (
        ("A", 5, 3, 1),
        ("B", 3, 2, 1),
        ("C", 7, 2, 2),
    ):
        continuous_engine.add_request(
            request_id, [0] * prompt_len, max_output, arrival=arrival
        )
    for step in continuous_engine.run(max_steps=5):
        print(f"time={step.iteration} plan={step.plan} outputs={step.outputs}")


if __name__ == "__main__":
    main()
