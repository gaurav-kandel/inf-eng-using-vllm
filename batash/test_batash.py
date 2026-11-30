from batash import BatashEngine, ContinuousBatchScheduler, PagedKVCache, Request
from batash.cache import locate_token


def test_logical_addressing():
    assert locate_token(9, 4, [7, 2, 9]) == (2, 9, 1)


def test_matching_prefix_length_is_block_aligned():
    cache = PagedKVCache(num_blocks=4, block_size=4)
    cache.acquire("A", [1, 2, 3, 4, 5, 6, 7, 8])
    cache.release("A")
    assert cache.matching_prefix_length([1, 2, 3, 4, 5, 6, 9, 9]) == 4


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


def test_continuous_batching_admits_arrivals_and_releases_finished_requests():
    scheduler = ContinuousBatchScheduler(token_budget=6, num_blocks=4, block_size=4)
    scheduler.add_request(Request("A", [0] * 5, 1, arrival=1))
    scheduler.add_request(Request("B", [0] * 3, 1, arrival=2))

    plan, completed = scheduler.step(current_time=1)
    assert plan == {"A": 5}
    assert completed == ["A"]
    assert scheduler.free_blocks == 4

    plan, completed = scheduler.step(current_time=2)
    assert plan == {"B": 3}
    assert completed == ["B"]


def test_engine_can_delegate_to_continuous_batching():
    engine = BatashEngine(
        token_budget=6,
        num_blocks=4,
        block_size=4,
        continuous_batching=True,
    )
    engine.add_request("A", [1, 2, 3, 4, 5], max_output=1, arrival=1)
    engine.add_request("B", [6, 7, 8], max_output=1, arrival=2)

    first = engine.step()
    second = engine.step()
    assert first.plan == {"A": 5}
    assert first.outputs == {"A": 5}
    assert second.plan == {"B": 3}
    assert second.outputs == {"B": 3}


def test_continuous_scheduler_can_preempt_and_requeue():
    scheduler = ContinuousBatchScheduler(
        token_budget=4,
        num_blocks=2,
        block_size=4,
        max_num_seqs=2,
        preemption_policy="fcfs",
    )
    old = Request("old", [0] * 4, 2, arrival=1)
    new = Request("new", [0] * 4, 2, arrival=2)
    scheduler.add_request(old)
    scheduler.add_request(new)
    scheduler.step(1)
    scheduler.step(2)
    victim = scheduler.choose_victim()
    assert victim is not None
    scheduler.preempt(victim)
    assert victim.preempted and victim.computed == 0
    assert victim in scheduler.waiting
