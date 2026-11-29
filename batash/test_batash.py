from batash import BatashEngine, PagedKVCache
from batash.cache import locate_token


def test_logical_addressing():
    assert locate_token(9, 4, [7, 2, 9]) == (2, 9, 1)


def test_prefix_reuse_and_release():
    cache = PagedKVCache(num_blocks=4, block_size=4)
    cache.acquire("A", [1, 2, 3, 4, 5])
    first_table = cache.table("A")
    cache.release("A")
    cache.acquire("B", [1, 2, 3, 4, 5])
    assert cache.table("B")[0] == first_table[0]
    assert cache.ref_counts[first_table[0]] == 1


def test_engine_runs_prefill_and_decode():
    engine = BatashEngine(token_budget=6, num_blocks=8, block_size=4)
    engine.add_request("A", [1, 2, 3, 4, 5], max_output=2)
    results = engine.run()
    assert results
    assert engine.requests["A"].finished
    assert len(engine.requests["A"].generated) == 2


def test_preemption_retains_history_and_resume_rebuilds():
    engine = BatashEngine(num_blocks=4, block_size=4)
    engine.add_request("A", [1, 2, 3, 4, 5], max_output=1)
    engine.step()
    released = engine.preempt("A")
    assert released
    engine.resume("A")
    assert engine.cache.lengths["A"] == 6
