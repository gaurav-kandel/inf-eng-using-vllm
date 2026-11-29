"""Run the Batash learning demo with ``python -m batash``."""

from .engine import BatashEngine


def main() -> None:
    engine = BatashEngine(token_budget=6, num_blocks=8, block_size=4)
    engine.add_request("A", [10, 11, 12, 13, 20], max_output=3)
    engine.add_request("B", [10, 11, 12, 13, 99], max_output=2)

    print("Batash — tiny vLLM-shaped learning engine")
    print("logical block tables:", engine.cache.snapshot()["tables"])
    for result in engine.run():
        print(f"step={result.iteration} plan={result.plan} outputs={result.outputs}")
    print("final state:", engine.state())


if __name__ == "__main__":
    main()
