"""Headless view-model for the cache visualizer (no pygame import here).

`CacheModel` listens to a `simulator.cache.Cache` and mirrors what a renderer
needs: a stable slot for every cached key (so blocks don't jump around when LRU
order changes), per-block metadata, short-lived "flash" highlights for hits,
inserts, evictions, write-through writes and flushes, rolling performance
metrics, an event log, and a policy history. It updates in O(events), never
O(capacity), per request.

`Comparison` runs one independent cache per fixed policy pair over the same
trace, for baseline comparison.

`grid_layout` picks a grid and cell size for any capacity and window size.
"""

import heapq
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

from simulator.cache import REPLACEMENT_POLICIES, WRITE_POLICIES, Cache

# How long each highlight stays visible, in seconds of wall-clock time.
FLASH_SECONDS = {"hit": 0.45, "insert": 0.45, "evict": 0.9, "wt": 0.6, "flush": 0.9}


VICTIM_REASONS = {"LRU": "least recently accessed",
                  "LFU": "fewest accesses (ties: least recently accessed)",
                  "FIFO": "inserted longest ago"}


class Sample(NamedTuple):
    """One point of the performance history. The rates are rolling averages;
    dirty_ratio is the share of cached blocks that are dirty at that moment."""
    requests: int
    hit_rate: float
    latency: float          # I/O latency per request
    backing_writes: float   # backing-store writes per request
    dirty_ratio: float


class LogEntry(NamedTuple):
    number: int             # requests processed when it happened
    kind: str               # "R", "W", "policy" or "flush"
    title: str
    detail: str


def describe_access(op: str, hit: bool, write_policy: str, evicted=()) -> str:
    """Outcome of one request, e.g. 'Miss · evicted 4 (dirty, written back)'.
    `evicted` is a sequence of (key, was_dirty)."""
    parts = ["Hit" if hit else "Miss"]
    if not hit:
        parts += [f"evicted {key}" + (" (dirty, written back)" if dirty else "")
                  for key, dirty in evicted] or ["block inserted"]
    if op == "W":
        parts.append("written through" if write_policy == "WT" else "marked dirty")
    elif hit:
        parts = ["Cache hit"]
    return " · ".join(parts)


def _flushed(n: int) -> str:
    return f"Flushed {n:,} dirty block{'' if n == 1 else 's'}"


@dataclass(frozen=True)
class GridLayout:
    cols: int
    rows: int
    cell: int       # cell edge in pixels
    fits: bool      # False if even 1px cells overflow (capacity too big for the window)


def grid_layout(capacity: int, width: int, height: int, max_cell: int = 96) -> GridLayout:
    """Largest square cells such that `capacity` cells fit in width x height."""
    capacity, width, height = max(1, capacity), max(1, width), max(1, height)
    cell = max(1, min(max_cell, int(math.sqrt(width * height / capacity))))
    while True:
        cols = max(1, width // cell)
        if cell == max_cell:  # small cache: prefer a compact, roughly square grid
            cols = min(cols, max(1, round(math.sqrt(capacity * 1.6))))
        rows = math.ceil(capacity / cols)
        if rows * cell <= height or cell == 1:
            return GridLayout(cols, rows, cell, rows * cell <= height)
        cell -= 1


class CacheModel:
    def __init__(self, cache, clock=time.monotonic, rolling_window: int = 1000,
                 log_size: int = 100):
        self.cache = cache
        self.clock = clock
        self.capacity = cache.capacity
        self.slots = [None] * self.capacity   # slot -> entry dict, or None when empty
        self.slot_of = {}                     # key -> slot
        self._free = list(range(self.capacity))  # ascending list is already a heap
        self.flashes = {}                     # slot -> {kind: born_time}
        self.policy = cache.policy
        self.last_key = None                  # key of the last processed request
        self.log = deque(maxlen=log_size)     # LogEntry, oldest first
        self._evicted = []                    # (key, dirty) seen just before an insert
        self._switch_flushed = 0              # blocks flushed by a switch in progress
        self._version = 0                     # bumps on every event
        self._victim = (None, None)           # (version, key) cache for `victim`
        self.policy_history = [(0, cache.policy)]   # (requests_seen, (repl, write))
        self.requests = 0
        self.cur_request_id = 0
        self.max_freq = 1
        self._window = deque(maxlen=rolling_window)   # (hit, latency, writes)
        self._sums = [0, 0.0, 0]
        self._totals = self._read_totals()    # cumulative (latency, writes) so far
        self.history = []                     # Sample, oldest first
        self._sample_every = 1

        for entry in cache.get_entries():     # pick up a pre-populated cache
            self._place(entry["key"], entry["freq"], entry["last_access"],
                        entry["inserted"], entry["dirty"])
        cache.add_listener(self.on_event)

    def close(self) -> None:
        self.cache.remove_listener(self.on_event)

    # --- event handling ----------------------------------------------------
    def _place(self, key, freq, last, inserted, dirty) -> int:
        slot = heapq.heappop(self._free)
        self.slots[slot] = {"key": key, "freq": freq, "last_access": last,
                            "inserted": inserted, "dirty": dirty}
        self.slot_of[key] = slot
        self.max_freq = max(self.max_freq, freq)
        return slot

    def _flash(self, slot, kind) -> None:
        self.flashes.setdefault(slot, {})[kind] = self.clock()

    def on_event(self, ev: dict) -> None:
        kind = ev["type"]
        self._version += 1
        if kind == "evict":
            slot = self.slot_of.pop(ev["key"])
            self._evicted.append((ev["key"], ev["dirty"]))
            self.slots[slot] = None
            heapq.heappush(self._free, slot)
            self._flash(slot, "evict")
        elif kind == "access":
            self._on_access(ev)
        elif kind == "flush":
            for key in ev["keys"]:
                slot = self.slot_of[key]
                self.slots[slot]["dirty"] = False
                self._flash(slot, "flush")
            if ev["reason"] == "policy_switch":   # reported with the policy change
                self._switch_flushed = len(ev["keys"])
            else:
                self._log("flush", "FLUSH", _flushed(len(ev["keys"])))
        elif kind == "policy_change":
            self._on_policy_change(ev["old"], ev["new"])

    def _on_policy_change(self, old, new) -> None:
        self.policy = new
        self.policy_history.append((self.requests, new))
        detail = []
        if old[0] != new[0]:
            detail.append("Replacement changed")
        if old[1] != new[1]:
            detail.append(_flushed(self._switch_flushed) if new[1] == "WT"
                          else "Writes now deferred")
        self._switch_flushed = 0
        title = ", ".join(f"{a} → {b}" for a, b in zip(old, new) if a != b)
        self._log("policy", title, " · ".join(detail))

    def _log(self, kind: str, title: str, detail: str) -> None:
        self.log.append(LogEntry(self.requests, kind, title, detail))

    def _on_access(self, ev: dict) -> None:
        key, rid = ev["key"], ev["request_id"]
        if ev["hit"]:
            slot = self.slot_of[key]
            entry = self.slots[slot]
            entry["freq"] += 1
            entry["last_access"] = rid
            self.max_freq = max(self.max_freq, entry["freq"])
            self._flash(slot, "hit")
        else:
            slot = self._place(key, 1, rid, rid, ev["dirty"])
            self._flash(slot, "insert")
        self.slots[slot]["dirty"] = ev["dirty"]
        if ev["op"] == "W" and self.policy[1] == "WT":
            self._flash(slot, "wt")

        evicted, self._evicted = self._evicted, []
        self.last_key = key
        self.requests += 1
        self.cur_request_id = rid
        op = ev["op"]
        self._log(op, f"{'READ' if op == 'R' else 'WRITE'} {key}",
                  describe_access(op, ev["hit"], self.policy[1], evicted))
        self._record(ev["hit"])

    def _read_totals(self) -> tuple:
        c = self.cache
        writes = c.backing_store_writes
        return (c.cost_model.latency(c.hits, c.backing_store_reads, writes, c.switches), writes)

    def _record(self, hit: bool) -> None:
        # Costs since the previous request, so flushes triggered by a policy
        # switch or the F key are charged to the next request.
        totals = self._read_totals()
        new = (int(hit), totals[0] - self._totals[0], totals[1] - self._totals[1])
        self._totals = totals
        if len(self._window) == self._window.maxlen:
            self._sums = [a - b for a, b in zip(self._sums, self._window[0])]
        self._window.append(new)
        self._sums = [a + b for a, b in zip(self._sums, new)]
        if self.requests % self._sample_every == 0:
            self.history.append(self.sample())
            if len(self.history) > 2000:  # keep memory and drawing cost bounded
                self.history = self.history[::2]
                self._sample_every *= 2

    # --- queries -----------------------------------------------------------
    def sample(self) -> Sample:
        """Performance metrics as of now."""
        n = max(1, len(self._window))
        cached = len(self.slot_of)
        return Sample(self.requests, self._sums[0] / n, self._sums[1] / n, self._sums[2] / n,
                      self.cache.dirty_blocks / cached if cached else 0.0)

    @property
    def rolling_hit_rate(self) -> float:
        return self.sample().hit_rate

    def age(self, entry: dict) -> int:
        """Requests since the block was last accessed (0 = the current request)."""
        return max(0, self.cur_request_id - entry["last_access"])

    @property
    def victim(self):
        """Key that the next miss would evict, or None while there is free space."""
        if len(self.slot_of) < self.capacity:
            return None
        if self._victim[0] != self._version:    # LFU lookup is O(capacity): cache it
            self._victim = (self._version, self.cache.next_victim())
        return self._victim[1]

    def flash_strength(self, slot: int, kind: str) -> float:
        """1.0 right after the event, fading linearly to 0.0."""
        born = self.flashes.get(slot, {}).get(kind)
        if born is None:
            return 0.0
        return max(0.0, 1.0 - (self.clock() - born) / FLASH_SECONDS[kind])

    def prune_flashes(self) -> None:
        """Drop expired highlights. Call about once per rendered frame."""
        now = self.clock()
        for slot in list(self.flashes):
            live = {k: t for k, t in self.flashes[slot].items()
                    if now - t < FLASH_SECONDS[k]}
            if live:
                self.flashes[slot] = live
            else:
                del self.flashes[slot]

    def entries(self) -> list:
        """Mirrored entries (key, freq, last_access, inserted, dirty), unordered."""
        return [dict(e) for e in self.slots if e is not None]

    def slot_at(self, col: int, row: int, layout: GridLayout):
        """Slot index at a grid cell, or None if outside the grid / capacity."""
        if not (0 <= col < layout.cols and 0 <= row < layout.rows):
            return None
        slot = row * layout.cols + col
        return slot if slot < self.capacity else None


def policy_metrics(cache) -> dict:
    """Comparison figures for one cache. Dirty blocks still waiting to be flushed
    are reported separately as `pending_writes`, and `total_cost` / `avg_latency`
    include them, so write-back isn't credited for writes it has only deferred."""
    s = cache.get_stats()
    pending = s["dirty_blocks"]
    cost = s["estimated_io_latency"] + pending * cache.cost_model.backing_write_cost
    n = s["requests"]
    return {"requests": n, "hit_rate": s["hits"] / n if n else 0.0,
            "avg_latency": cost / n if n else 0.0,
            "backing_writes": s["backing_store_writes"], "pending_writes": pending,
            "total_cost": cost}


class Comparison:
    """One independent cache per fixed (replacement, write) pair, all fed the same
    requests. Advance it lazily: it only costs time when it is being looked at."""

    def __init__(self, capacity: int, cost_model=None):
        self.caches = {(r, w): Cache(capacity, r, w, cost_model)
                       for r in REPLACEMENT_POLICIES for w in WRITE_POLICIES}
        self.position = 0          # requests fed to every cache
        self.finished = False

    def advance_to(self, target: int, request_at, deadline: float = None) -> bool:
        """Feed requests `request_at(i)` for i up to `target`. Stops early once
        `deadline` (a time.perf_counter value) passes. Returns True if caught up."""
        while self.position < target:
            req = request_at(self.position)
            for cache in self.caches.values():
                cache.access(req)
            self.position += 1
            if deadline is not None and time.perf_counter() > deadline:
                break
        return self.position >= target

    def finish(self) -> None:
        """End-of-trace flush for every cache (once)."""
        if not self.finished:
            for cache in self.caches.values():
                cache.end_trace()
            self.finished = True

    def results(self) -> dict:
        return {pair: policy_metrics(cache) for pair, cache in self.caches.items()}
