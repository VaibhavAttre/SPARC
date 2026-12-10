"""Cache simulator: switchable LRU/FIFO/LFU replacement and WT/WB write policy,
on top of libCacheSim's PluginCache.

libCacheSim owns capacity, hit/miss detection and eviction execution. We keep
metadata for all three replacement policies at once (recency order, insertion
order, hit counts), so `set_policy` can change the rule at any time without
touching the cache contents. Dirty blocks (write-back) are tracked in a set.

Write semantics (README MVP assumptions):
* Write-allocate: a write miss loads the block (one backing read), then the
  write is applied under the active write policy.
* Write-through (WT): every write request is also written to the backing store.
* Write-back (WB): a write only marks the block dirty. The backing write happens
  when the dirty block is evicted or flushed.
* Switching WB -> WT flushes every dirty block first (counted as flush writes).

Requests use the SPARC trace format (request_id, op, key, size, phase), either
as a dict (e.g. a csv.DictReader row) or any object with those attributes.
`phase` and `timestamp` are ignored. `size` is in logical block units (the MVP
uses 1, so capacity is a block count). Needs libcachesim (Linux/WSL/macOS only).
"""

from collections import OrderedDict
from dataclasses import dataclass

from libcachesim import PluginCache, ReqOp, Request

REPLACEMENT_POLICIES = ("LRU", "FIFO", "LFU")
WRITE_POLICIES = ("WT", "WB")
_OPS = {"R": ReqOp.OP_READ, "W": ReqOp.OP_WRITE}


@dataclass(frozen=True)
class CostModel:
    """Configurable simulation costs (abstract units, not measured hardware time).

    Latency = hits * cache_hit_cost
            + backing reads * backing_read_cost    (every miss, incl. write-allocate)
            + backing writes * backing_write_cost  (WT writes + dirty evictions + flushes)
            + policy switches * switch_overhead_cost
    A miss pays only the backing read, not an extra cache_hit_cost. The defaults
    are placeholders; keep one CostModel fixed across all compared policies.
    """

    cache_hit_cost: float = 1.0
    backing_read_cost: float = 100.0
    backing_write_cost: float = 100.0
    switch_overhead_cost: float = 0.0
    dirty_residency_cost: float = 0.0

    def __post_init__(self):
        for name in ("cache_hit_cost", "backing_read_cost",
                     "backing_write_cost", "switch_overhead_cost", "dirty_residency_cost"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")

    def dirty_penalty(self, dirty_block_requests) -> float:
        """Durability penalty for a span: dirty blocks resident, summed over requests.
        Reported separately from latency (it models risk, not time)."""
        return dirty_block_requests * self.dirty_residency_cost

    def latency(self, hits=0, backing_reads=0, backing_writes=0, switches=0) -> float:
        """Latency for the given event counts. Pass per-window diffs for a window."""
        return (hits * self.cache_hit_cost
                + backing_reads * self.backing_read_cost
                + backing_writes * self.backing_write_cost
                + switches * self.switch_overhead_cost)

    def latency_from_stats(self, stats: dict) -> float:
        """Latency for a `Cache.get_stats()` dict (cumulative, or a diff of two)."""
        return self.latency(stats["hits"], stats["backing_store_reads"],
                            stats["backing_store_writes"], stats["switches"])


def _field(req, name, default=None):
    if isinstance(req, dict):
        return req.get(name, default)
    return getattr(req, name, default)


def _check(value, allowed, what) -> str:
    value = str(value).upper()
    if value not in allowed:
        raise ValueError(f"{what} must be one of {allowed}, got {value!r}")
    return value


class Cache:
    def __init__(self, capacity: int, replacement: str = "LRU", write_policy: str = "WT",
                 cost_model: CostModel = None):
        """`capacity` is in size units; with size=1 requests it is a block count."""
        self.capacity = capacity
        self.cost_model = cost_model if cost_model is not None else CostModel()
        self._replacement = _check(replacement, REPLACEMENT_POLICIES, "replacement")
        self._write_policy = _check(write_policy, WRITE_POLICIES, "write_policy")

        # Metadata for every replacement policy, kept current whichever is active.
        # The OrderedDicts map key -> logical request_id (last access / insertion).
        self._recency = OrderedDict()  # least recently used first (LRU)
        self._arrival = OrderedDict()  # insertion order, never reordered (FIFO)
        self._freq = {}                # hits+1 per key (LFU)
        self._listeners = []           # optional observers, see add_listener
        self._dirty = set()            # keys modified but not yet written back
        self._size = {}                # key -> size, for byte accounting

        # Cumulative event counters (diff two get_stats() with Cache.diff).
        self.hits = 0
        self.misses = 0
        self.reads = 0
        self.writes = 0
        self.evictions = 0              # all evictions, clean and dirty
        self.dirty_evictions = 0        # WB: dirty victim written on eviction
        self.backing_store_reads = 0    # every miss loads the block (incl. write-allocate)
        self.wt_writes = 0              # WT: one backing write per write request
        self.write_policy_flushes = 0   # dirty blocks flushed by a WB -> WT switch
        self.final_flush_writes = 0     # dirty blocks flushed by flush_all / end_trace
        self.bytes_read = 0
        self.bytes_written = 0
        self.replacement_switches = 0
        self.write_policy_switches = 0
        self.dirty_block_requests = 0
        self.switches = 0               # set_policy calls that changed the pair

        self._cache = PluginCache(
            cache_size=capacity,
            cache_init_hook=lambda _params: None,
            cache_hit_hook=self._on_hit,
            cache_miss_hook=self._on_miss,
            cache_eviction_hook=self._pick_victim,
            cache_remove_hook=lambda _data, _obj_id: None,
            cache_free_hook=lambda _data: None,  # the binding rejects None
        )

    # --- policy ------------------------------------------------------------
    @property
    def replacement(self) -> str:
        return self._replacement

    @property
    def write_policy(self) -> str:
        return self._write_policy

    @property
    def policy(self) -> tuple:
        return (self._replacement, self._write_policy)

    def set_policy(self, replacement: str = None, write_policy: str = None) -> None:
        """Switch policies without clearing the cache. `None` keeps the current one.

        Both arguments are validated before anything changes. Going WB -> WT
        flushes all dirty blocks first. A call that changes the pair counts as
        one switch.
        """
        new_repl = self._replacement if replacement is None else _check(
            replacement, REPLACEMENT_POLICIES, "replacement")
        new_write = self._write_policy if write_policy is None else _check(
            write_policy, WRITE_POLICIES, "write_policy")
        if (new_repl, new_write) == self.policy:
            return
        old = self.policy
        if self._write_policy == "WB" and new_write == "WT":
            self.write_policy_flushes += self._flush_dirty("policy_switch")
        if new_repl != self._replacement:
            self.replacement_switches += 1
        if new_write != self._write_policy:
            self.write_policy_switches += 1
        self._replacement, self._write_policy = new_repl, new_write
        self.switches += 1
        if self._listeners:
            self._emit(type="policy_change", old=old, new=self.policy)

    # --- observers ---------------------------------------------------------
    def add_listener(self, fn) -> None:
        """Register `fn(event: dict)` to observe the cache (e.g. a visualizer).

        Events (all dicts with a "type" key):
          access        request_id, key, op, hit, dirty   (after the request is applied)
          evict         key, dirty                        (before the new block is inserted)
          flush         reason ("policy_switch"|"final"), keys
          policy_change old, new                          ((replacement, write) pairs)
        With no listener attached, nothing is built or called, so the simulator
        runs at full speed during training and baseline runs.
        """
        self._listeners.append(fn)

    def remove_listener(self, fn) -> None:
        self._listeners.remove(fn)

    def _emit(self, **event) -> None:
        for fn in self._listeners:
            fn(event)

    # --- libCacheSim hooks -------------------------------------------------
    def _on_hit(self, _data, req):
        key = req.obj_id
        self._recency.move_to_end(key)
        self._recency[key] = req.clock_time
        self._freq[key] += 1

    def _on_miss(self, _data, req):  # fires when the object is inserted
        key = req.obj_id
        self._recency[key] = req.clock_time
        self._arrival[key] = req.clock_time
        self._freq[key] = 1

    def _pick_victim(self, _data, _req):
        victim = self.next_victim()
        del self._recency[victim], self._arrival[victim], self._freq[victim]
        self.evictions += 1
        was_dirty = victim in self._dirty
        if was_dirty:
            self._dirty.discard(victim)
            self.dirty_evictions += 1
            self.bytes_written += self._size[victim]
        del self._size[victim]
        if self._listeners:
            self._emit(type="evict", key=victim, dirty=was_dirty)
        return victim

    # --- public API --------------------------------------------------------
    @property
    def requests(self) -> int:
        return self.hits + self.misses

    def keys(self) -> list:
        """Cached keys, least recently used first."""
        return list(self._recency)

    def access(self, req) -> bool:
        """Process one request. Returns True on a hit, False on a miss."""
        op = str(_field(req, "op", "R")).strip().upper()
        if op not in _OPS:
            raise ValueError(f"op must be 'R' or 'W', got {op!r}")
        key = int(_field(req, "key"))
        size = int(_field(req, "size", 1))
        lib_req = Request(
            obj_id=key,
            obj_size=size,
            clock_time=int(_field(req, "request_id", self.requests)),
            op=_OPS[op],
        )
        hit = bool(self._cache.get(lib_req))  # may evict; the block is cached after
        if hit:
            self.hits += 1
        else:
            self.misses += 1
            self.backing_store_reads += 1
            self.bytes_read += size
            self._size[key] = size

        if op == "R":
            self.reads += 1
        else:
            self.writes += 1
            if self._write_policy == "WB":
                self._dirty.add(key)
            else:
                self.wt_writes += 1
                self.bytes_written += size
        self.dirty_block_requests += len(self._dirty)
        if self._listeners:
            self._emit(type="access", request_id=lib_req.clock_time, key=key, op=op,
                       hit=hit, dirty=key in self._dirty)
        return hit

    def next_victim(self):
        """Key the active replacement policy would evict next, or None if the
        cache is empty. Read-only. O(1) for LRU/FIFO, O(capacity) for LFU."""
        if not self._recency:
            return None
        if self._replacement == "LRU":
            return next(iter(self._recency))
        if self._replacement == "FIFO":
            return next(iter(self._arrival))
        # LFU: lowest count; min() takes the first minimum, i.e. the LRU one
        return min(self._recency, key=self._freq.__getitem__)

    @property
    def dirty_blocks(self) -> int:
        return len(self._dirty)

    def get_entries(self) -> list:
        """Snapshot of every cached block, least recently used first. O(capacity):
        meant for visualization and debugging, not for per-request use in training.

        Each entry: key, size, dirty, freq (access count), last_access and
        inserted (both logical request_ids).
        """
        return [
            {"key": k, "size": self._size[k], "dirty": k in self._dirty,
             "freq": self._freq[k], "last_access": last,
             "inserted": self._arrival[k]}
            for k, last in self._recency.items()
        ]

    def _flush_dirty(self, reason: str) -> int:
        """Write every dirty block to the backing store. Returns how many."""
        n = len(self._dirty)
        self.bytes_written += sum(self._size[k] for k in self._dirty)
        if self._listeners and n:
            self._emit(type="flush", reason=reason, keys=sorted(self._dirty))
        self._dirty.clear()
        return n

    def flush_all(self) -> int:
        """Final flush: write all dirty blocks, counted as `final_flush_writes`."""
        n = self._flush_dirty("final")
        self.final_flush_writes += n
        return n

    def end_trace(self) -> dict:
        """Flush remaining dirty blocks and return final stats. Call once per run,
        so write-back is not credited for writes it merely deferred past the end."""
        self.flush_all()
        return self.get_stats()

    @property
    def backing_store_writes(self) -> int:
        return (self.wt_writes + self.dirty_evictions
                + self.write_policy_flushes + self.final_flush_writes)

    def get_stats(self) -> dict:
        """Cumulative counters plus current state. Use `Cache.diff` for a window."""
        writes_out = self.backing_store_writes
        return {
            "estimated_io_latency": self.cost_model.latency(
                self.hits, self.backing_store_reads, writes_out, self.switches),
            "requests": self.requests,
            "hits": self.hits,
            "misses": self.misses,
            "reads": self.reads,
            "writes": self.writes,
            "evictions": self.evictions,
            "dirty_evictions": self.dirty_evictions,
            "backing_store_reads": self.backing_store_reads,
            "backing_store_writes": writes_out,
            "wt_writes": self.wt_writes,
            "write_policy_flushes": self.write_policy_flushes,
            "final_flush_writes": self.final_flush_writes,
            "bytes_read": self.bytes_read,
            "bytes_written": self.bytes_written,
            "switches": self.switches,
            "replacement_switches": self.replacement_switches,
            "write_policy_switches": self.write_policy_switches,
            "dirty_blocks": len(self._dirty),
            "n_objects": len(self._recency),
            "replacement": self._replacement,
            "write_policy": self._write_policy,
            "dirty_block_requests": self.dirty_block_requests,
        }

    # Keys of get_stats() that only ever grow; everything else is current state.
    CUMULATIVE = (
        "estimated_io_latency", "requests", "hits", "misses", "reads", "writes",
        "evictions", "dirty_evictions", "dirty_block_requests", "backing_store_reads", "backing_store_writes",
        "bytes_written", "switches", "replacement_switches", "write_policy_switches",
        "wt_writes", "write_policy_flushes", "final_flush_writes", "bytes_read",
    )

    @staticmethod
    def diff(before: dict, after: dict) -> dict:
        """Stats for the span between two get_stats() snapshots: cumulative
        counters are subtracted, state fields (dirty_blocks, policy, ...) are
        taken from `after`."""
        out = dict(after)
        for k in Cache.CUMULATIVE:
            out[k] = after[k] - before[k]
        return out
    
    def close(self) -> None:
        """Release the libCacheSim cache. Call this when you are done with a Cache.
        The Cache hands its own methods to PluginCache as hooks and also holds the
        PluginCache, so the two keep each other alive. Python's garbage collector cannot
        see through the native PluginCache, so without close() every dropped Cache leaks
        its libCacheSim memory (about 18 MB per 50,000-request episode when measured).
        get_stats() and get_entries() still work afterwards; access() does not.
        """
        self._cache = None
