import random

import pytest

pytest.importorskip("libcachesim")

from simulator.cache import Cache
from visualization.model import CacheModel, GridLayout, grid_layout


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
    assert len(model.hit_history) <= 2000


def test_slot_at():
    cache = Cache(capacity=10)
    model = CacheModel(cache)
    lay = GridLayout(cols=4, rows=3, cell=10, fits=True)
    assert model.slot_at(1, 1, lay) == 5
    assert model.slot_at(1, 2, lay) == 9
    assert model.slot_at(2, 2, lay) is None       # slot 10 >= capacity 10
    assert model.slot_at(9, 0, lay) is None


def test_recent_requests_and_description():
    from visualization.model import describe_request
    cache = Cache(capacity=1, write_policy="WB")
    model = CacheModel(cache)
    cache.access(req(0, 1, "W"))
    cache.access(req(1, 2))                       # evicts dirty key 1
    prev, cur = model.recent
    assert (prev["key"], prev["hit"], prev["op"]) == (1, False, True and "W")
    assert (cur["key"], cur["evicted"], cur["evicted_dirty"]) == (2, 1, True)
    assert "evicted key 1 (dirty, written back)" in describe_request(cur)
    assert "write deferred" in describe_request(prev)
    cache.access(req(2, 2, "W"))
    assert model.recent[-1]["evicted"] is None and model.recent[-1]["hit"] is True
    assert len(model.recent) == 2


def test_describe_write_through_and_hit():
    from visualization.model import describe_request
    cache = Cache(capacity=2, write_policy="WT")
    model = CacheModel(cache)
    cache.access(req(0, 1))
    cache.access(req(1, 1, "W"))
    assert describe_request(model.recent[-1]) == "HIT; written through to storage"
