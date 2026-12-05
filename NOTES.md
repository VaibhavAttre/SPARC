> Current cost model might make write-back inherently preferable to write-through for the same replacement policy.

Since write-back can combine repeated writes and you don't penalize dirty-block residency or delayed persistence, the RL agent may simply learn to always select WB rather than meaningfully adapting write policies.

I would test this through the fixed-policy baselines before modifying the model. If the results confirm this concern, consider introducing a modeled durability constraint or dirty-block residency penalty and documenting its assumptions.

> Also worth noting cache.py's LFU uses an O(n) implementation as compared to O(1) for other policies. Shouldn't impact
the 

## Refactor: duplication between `environment/gym_env.py` and `simulator/cache.py`

Status: proposed, not yet implemented. The split itself is sensible (`Cache` simulates; `CacheEnv` handles windows, observations and reward), but the env keeps its own copy of a few things `Cache` already knows.

### Worth fixing

- [ ] **1. Current policy is stored twice.** `CacheEnv._action` mirrors `cache.policy`. A direct `env.cache.set_policy(...)` call would leave the observation's one-hot reporting the old policy. Derive it and delete the assignments to `self._action` in `__init__`, `reset` and `step`:

  ```python
  @property
  def _action(self) -> int:
      return ACTIONS.index(self._cache.policy)
  ```

- [ ] **2. Each request is converted back and forth.** `_prepare` turns `op` strings into an `is_write` bool array; `step` turns each bool back into `"W"`/`"R"` and builds a dict; `Cache.access` then looks up, uppercases, validates and casts every field again, in the hottest training loop. Add a typed entry point that the env calls directly (`_prepare` already validates the trace):

  ```python
  def access(self, req) -> bool:
      # parse and validate the dict/object, then:
      return self.access_fields(key, size, is_write, request_id)

  def access_fields(self, key: int, size: int, is_write: bool, request_id: int) -> bool:
      ...  # current body of access() from `lib_req = Request(...)` down
  ```

  Time an episode before and after to measure the gain.

- [ ] **3. Policy list is defined twice.** `ACTIONS` retypes the names in `REPLACEMENT_POLICIES` and `WRITE_POLICIES`, in a different order. Reorder the constant to `("LRU", "LFU", "FIFO")` and use `ACTIONS = tuple(itertools.product(REPLACEMENT_POLICIES, WRITE_POLICIES))`. Action numbering stays the same.

- [ ] **4. Env works out costs itself.** `CacheEnv._max_request_cost` depends on how `CostModel` charges a request. Move it to a `CostModel.max_request_cost` property.

Suggested order: 1, 3, 4 first (small, and they stop the two files drifting apart), then 2.

### Smaller cleanups

- [ ] `write_fraction` is recomputed from the trace; `stats["writes"] / n` is the same number.
- [ ] `_window_index` can be computed as `start // self.window`.
- [ ] `load_trace` and `_prepare` both check columns and ops; a shared `validate_trace(df)` would cover CSVs and DataFrames.
- [ ] In `cache.py`, `latency_from_stats` has no callers outside its test (its wrong dict keys are now fixed), `backing_store_reads` always equals `misses`, and the `CUMULATIVE` tuple has to be kept in sync with `get_stats()` by hand.

### Looks redundant, but keep it

- **`_last_seen` vs `cache._recency`:** `_recency` only holds cached keys, so it depends on the policy. `_last_seen` includes evicted keys, so `locality` describes the workload itself.
- **Three `get_stats()` snapshots in `step`:** `before` charges switch flushes to this window, `state` reads dirty blocks before the final flush, and the last one includes that flush in the cost. Order matters.

### Testing

`test_fixed_action_matches_a_plain_cache_loop` guards the change to item 2. Tests need `libcachesim`, so run them in WSL or Linux.