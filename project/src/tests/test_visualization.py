import random

import pytest

pytest.importorskip("libcachesim")

from simulator.cache import Cache
from visualization.model import (CacheModel, Comparison, GridLayout, describe_access,
                                 grid_layout, policy_metrics)


class FakeClock:
    t = 0.0

    def __call__(self):
        return self.t


def req(i, key, op="R"):
    return {"request_id": i, "op": op, "key": key, "size": 1}


def mirror_matches(cache, model):
    want = sorted((e["key"], e["freq"], e["last_access"], e["inserted"], e["dirty"])
                  for e in cache.get_entries())
    got = sorted((e["key"], e["freq"], e["last_access"], e["inserted"], e["dirty"])
                 for e in model.entries())
    return want == got


@pytest.mark.parametrize("capacity", [1, 7, 16, 100, 5000, 250_000])
def test_grid_layout_fits_any_capacity(capacity):
    lay = grid_layout(capacity, 900, 600)
    assert lay.cols * lay.rows >= capacity
    if lay.fits:
        assert lay.cols * lay.cell <= 900 and lay.rows * lay.cell <= 600
    assert lay.cell >= 1


def test_grid_layout_small_cache_gets_big_cells_but_capped():
    assert grid_layout(4, 900, 600).cell == 96
    assert isinstance(grid_layout(16, 900, 600), GridLayout)


def test_grid_layout_flags_overflow_instead_of_crashing():
    assert grid_layout(10_000_000, 400, 300).fits is False


def test_mirror_tracks_cache_through_random_workload_and_policy_switches():
    rng = random.Random(1)
    cache = Cache(capacity=20, write_policy="WB")
    model = CacheModel(cache)
    for i in range(3000):
        cache.access(req(i, rng.randrange(60), rng.choice("RRW")))
        if i % 500 == 250:
            cache.set_policy(rng.choice(["LRU", "LFU", "FIFO"]), rng.choice(["WT", "WB"]))
    cache.end_trace()
    assert mirror_matches(cache, model)
    assert model.requests == 3000
    assert len(model.slot_of) == len(cache.get_entries())


def test_slots_are_stable_and_unique():
    cache = Cache(capacity=3)
    model = CacheModel(cache)
    for i, k in enumerate([1, 2, 3]):
        cache.access(req(i, k))
    before = dict(model.slot_of)
    cache.access(req(3, 1))                       # hit: no movement
    assert model.slot_of == before
    cache.access(req(4, 9))                       # evicts LRU key 2, 9 takes its slot
    assert model.slot_of[9] == before[2] and 2 not in model.slot_of
    assert model.slot_of[1] == before[1] and model.slot_of[3] == before[3]
    assert len(set(model.slot_of.values())) == 3


def test_model_picks_up_prepopulated_cache():
    cache = Cache(capacity=4)
    for i in range(3):
        cache.access(req(i, i))
    model = CacheModel(cache)
    assert mirror_matches(cache, model)


def test_flashes_fade_and_prune():
    clock = FakeClock()
    cache = Cache(capacity=2)
    model = CacheModel(cache, clock=clock)
    cache.access(req(0, 1))
    slot = model.slot_of[1]
    assert model.flash_strength(slot, "insert") == 1.0
    clock.t = 0.2
    assert 0 < model.flash_strength(slot, "insert") < 1
    clock.t = 5.0
    assert model.flash_strength(slot, "insert") == 0.0
    model.prune_flashes()
    assert model.flashes == {}


def test_evict_dirty_and_flush_flashes():
    clock = FakeClock()
    cache = Cache(capacity=1, write_policy="WB")
    model = CacheModel(cache, clock=clock)
    cache.access(req(0, 1, "W"))
    slot = model.slot_of[1]
    assert model.slots[slot]["dirty"] is True
    cache.access(req(1, 2))                       # evicts dirty 1 into the same slot
    assert model.flash_strength(slot, "evict") == 1.0
    cache.access(req(2, 2, "W"))
    cache.set_policy(write_policy="WT")           # flush
    assert model.slots[slot]["dirty"] is False
    assert model.flash_strength(slot, "flush") == 1.0


def test_wt_write_flash_only_under_write_through():
    clock = FakeClock()
    cache = Cache(capacity=2, write_policy="WT")
    model = CacheModel(cache, clock=clock)
    cache.access(req(0, 1, "W"))
    assert model.flash_strength(model.slot_of[1], "wt") == 1.0
    cache.set_policy(write_policy="WB")
    cache.access(req(1, 2, "W"))
    assert model.flash_strength(model.slot_of[2], "wt") == 0.0


def test_rolling_hit_rate_and_policy_history():
    cache = Cache(capacity=2)
    model = CacheModel(cache, rolling_window=4)
    for i, k in enumerate([1, 1, 1, 1, 1, 2]):
        cache.access(req(i, k))
    # last 4 requests: hit, hit, hit, miss
    assert model.rolling_hit_rate == pytest.approx(0.75)
    cache.set_policy("LFU")
    assert model.policy_history == [(0, ("LRU", "WT")), (6, ("LFU", "WT"))]


def test_hit_history_is_bounded():
    cache = Cache(capacity=2)
    model = CacheModel(cache)
    for i in range(10_000):
        cache.access(req(i, i % 3))
    assert len(model.history) <= 2000


def test_slot_at():
    cache = Cache(capacity=10)
    model = CacheModel(cache)
    lay = GridLayout(cols=4, rows=3, cell=10, fits=True)
    assert model.slot_at(1, 1, lay) == 5
    assert model.slot_at(1, 2, lay) == 9
    assert model.slot_at(2, 2, lay) is None       # slot 10 >= capacity 10
    assert model.slot_at(9, 0, lay) is None


def test_describe_access():
    assert describe_access("R", True, "WT") == "Cache hit"
    assert describe_access("R", False, "WT") == "Miss · block inserted"
    assert describe_access("W", True, "WB") == "Hit · marked dirty"
    assert describe_access("W", True, "WT") == "Hit · written through"
    assert describe_access("R", False, "WB", [(4, True)]) == "Miss · evicted 4 (dirty, written back)"


def test_event_log_records_requests_switches_and_flushes():
    cache = Cache(capacity=2, write_policy="WB")
    model = CacheModel(cache)
    cache.access(req(0, 1, "W"))
    cache.access(req(1, 2, "W"))
    cache.access(req(2, 3))                       # evicts dirty 1
    assert model.log[-1] == (3, "R", "READ 3", "Miss · evicted 1 (dirty, written back)")
    cache.set_policy("LFU", "WT")                 # one entry, including the flush
    assert model.log[-1] == (3, "policy", "LRU → LFU, WB → WT",
                             "Replacement changed · Flushed 1 dirty block")
    cache.set_policy(write_policy="WB")
    assert model.log[-1].detail == "Writes now deferred"
    cache.access(req(3, 3, "W"))
    cache.flush_all()
    assert model.log[-1][1:] == ("flush", "FLUSH", "Flushed 1 dirty block")
    assert len(model.log) == 7


@pytest.mark.parametrize("policy", ["LRU", "LFU", "FIFO"])
def test_victim_is_the_block_actually_evicted(policy):
    rng = random.Random(2)
    cache = Cache(capacity=8, replacement=policy)
    model = CacheModel(cache)
    evicted = []
    cache.add_listener(lambda ev: ev["type"] == "evict" and evicted.append(ev["key"]))
    checked = 0
    for i in range(1000):
        predicted, before = model.victim, len(evicted)
        assert (predicted is None) == (len(model.slot_of) < 8)
        cache.access(req(i, rng.randrange(25)))
        if len(evicted) > before:
            assert evicted[-1] == predicted
            checked += 1
    assert checked > 100


def test_victim_follows_a_policy_switch_and_age():
    cache = Cache(capacity=3)
    model = CacheModel(cache)
    for i, k in enumerate([1, 2, 3, 1, 1, 2]):
        cache.access(req(i, k))
    assert model.victim == 3                      # LRU
    cache.set_policy("FIFO")
    assert model.victim == 1
    cache.set_policy("LFU")
    assert model.victim == 3
    assert model.age(model.slots[model.slot_of[3]]) == 3
    assert model.age(model.slots[model.slot_of[2]]) == 0


def test_rolling_performance_metrics():
    cache = Cache(capacity=2, write_policy="WB")
    model = CacheModel(cache, rolling_window=2)
    cache.access(req(0, 1, "W"))                  # miss: one read
    assert model.history[-1] == (1, 0.0, 100.0, 0.0, 1.0)
    cache.access(req(1, 1))                       # hit
    cache.set_policy(write_policy="WT")           # flush, charged to the next request
    cache.access(req(2, 1))                       # hit
    assert model.history[-1] == (3, 1.0, (1 + 101) / 2, 0.5, 0.0)


def test_comparison_runs_independent_fixed_policies():
    rng = random.Random(3)
    trace = [req(i, rng.randrange(30), rng.choice("RW")) for i in range(500)]
    comp = Comparison(capacity=8)
    assert len(comp.caches) == 6
    assert comp.advance_to(200, trace.__getitem__)
    assert comp.position == 200
    assert not comp.advance_to(500, trace.__getitem__, deadline=0)   # budget spent
    assert comp.position == 201
    assert comp.advance_to(500, trace.__getitem__)
    before = comp.results()
    comp.finish()
    comp.finish()
    after = comp.results()
    for (repl, write), cache in comp.caches.items():
        alone = Cache(8, repl, write)
        for r in trace:
            alone.access(r)
        alone.end_trace()
        assert cache.get_stats() == alone.get_stats()
        # pending writes are already counted in the cost before the final flush
        assert before[(repl, write)]["total_cost"] == after[(repl, write)]["total_cost"]
        assert after[(repl, write)]["pending_writes"] == 0
    assert before[("LRU", "WB")]["pending_writes"] > 0
    assert policy_metrics(Cache(2))["hit_rate"] == 0.0


def test_viewer_keeps_baselines_level_with_playback():
    pytest.importorskip("pygame")
    pd = pytest.importorskip("pandas")
    import pygame

    from visualization.app import Viewer

    rng = random.Random(4)
    trace = pd.DataFrame([{**req(i, rng.randrange(30), rng.choice("RW")), "phase": "p"}
                          for i in range(300)])
    viewer = Viewer(trace, 8, "LRU", "WT", 0)
    viewer.step(100)
    assert viewer.comparison.position == 0        # closed view costs nothing
    viewer.handle_key(pygame.K_b)
    while viewer.comparison.position < viewer.i:
        viewer.advance(0)
    while not viewer.done:
        viewer.step(50)
        assert viewer.comparison.position == viewer.i
    assert viewer.comparison.finished
    assert viewer.comparison.results()[("LRU", "WT")] == policy_metrics(viewer.cache)
    viewer.handle_key(pygame.K_r)
    assert viewer.comparison.position == 0 and viewer.compare_open
