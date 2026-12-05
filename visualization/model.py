"""Headless view-model for the cache visualizer (no pygame import here).

`CacheModel` listens to a `simulator.cache.Cache` and mirrors what a renderer
needs: a stable slot for every cached key (so blocks don't jump around when LRU
order changes), per-block metadata, short-lived "flash" highlights for hits,
inserts, evictions, write-through writes and flushes, a rolling hit rate, and a
policy history. It updates in O(events), never O(capacity), per request.

`grid_layout` picks a grid and cell size for any capacity and window size.
"""

import heapq
import math
import time
from collections import deque
from dataclasses import dataclass

# How long each highlight stays visible, in seconds of wall-clock time.
FLASH_SECONDS = {"hit": 0.45, "insert": 0.45, "evict": 0.9, "wt": 0.6, "flush": 0.9}


def describe_request(rec: dict) -> str:
    """One-line outcome of a processed request, e.g. 'MISS, loaded; evicted key 4 (dirty,
    written back); write deferred (dirty)'."""
    parts = ["HIT" if rec["hit"] else "MISS, loaded from storage"]
    if rec["evicted"] is not None:
        parts.append(f"evicted key {rec['evicted']}"
                     + (" (dirty, written back)" if rec["evicted_dirty"] else " (clean)"))
    if rec["op"] == "W":
        parts.append("written through to storage" if rec["write_policy"] == "WT"
                     else "write deferred (block now dirty)")
    return "; ".join(parts)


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
    def __init__(self, cache, clock=time.monotonic, rolling_window: int = 1000):
        self.cache = cache
        self.clock = clock
        self.capacity = cache.capacity
        self.slots = [None] * self.capacity   # slot -> entry dict, or None when empty
        self.slot_of = {}                     # key -> slot
        self._free = list(range(self.capacity))  # ascending list is already a heap
        self.flashes = {}                     # slot -> {kind: born_time}
        self.policy = cache.policy
        self.recent = deque(maxlen=2)         # last two processed requests, oldest first
        self._pending_evict = None            # (key, dirty) seen just before an insert
        self.policy_history = [(0, cache.policy)]   # (requests_seen, (repl, write))
        self.requests = 0
        self.cur_request_id = 0
        self.max_freq = 1
        self._window = deque(maxlen=rolling_window)
        self._window_hits = 0
        self.hit_history = []                 # (requests_seen, rolling_hit_rate)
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
        if kind == "evict":
            slot = self.slot_of.pop(ev["key"])
            self._pending_evict = (ev["key"], ev["dirty"])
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
        elif kind == "policy_change":
            self.policy = ev["new"]
            self.policy_history.append((self.requests, ev["new"]))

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

        evicted, evicted_dirty = self._pending_evict or (None, False)
        self._pending_evict = None
        self.recent.append({
            "request_id": rid, "op": ev["op"], "key": key, "hit": ev["hit"], "slot": slot,
            "evicted": evicted, "evicted_dirty": evicted_dirty, "write_policy": self.policy[1]})

        self.requests += 1
        self.cur_request_id = rid
        if len(self._window) == self._window.maxlen:
            self._window_hits -= self._window[0]
        self._window.append(1 if ev["hit"] else 0)
        self._window_hits += 1 if ev["hit"] else 0
        if self.requests % self._sample_every == 0:
            self.hit_history.append((self.requests, self.rolling_hit_rate))
            if len(self.hit_history) > 2000:  # keep memory and drawing cost bounded
                self.hit_history = self.hit_history[::2]
                self._sample_every *= 2

    # --- queries -----------------------------------------------------------
    @property
    def rolling_hit_rate(self) -> float:
        return self._window_hits / len(self._window) if self._window else 0.0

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
