"""Generate train / validation / test trace sets for the cache-policy RL project.

Usage (from the repo root):
    python workloads/generate_splits.py
    python workloads/generate_splits.py --train-sets 6 --val-sets 3 --test-sets 3

Each "set" is one call to generate_all(), i.e. one trace of every workload type
(zipf, temporal, scan, hot_shift, write_ramp, write_dispersion, mixed) made from
one seed. Files land in <out>/<split>/<workload>_<set>.csv, for example
data/train/hot_shift_02.csv.

Held-out structure
------------------
Validation and test traces differ from training traces in more than their seed:
  * Zipf skew (alpha) values the agent never trains on,
  * different hot-set shift points (and recurring hot sets in test),
  * a step write ramp (val) and a reversed write-heavy -> read-heavy ramp (test),
  * different repeated/dispersed write orders and switch points,
  * mixed schedules with their own phase order and lengths.
That is what lets validation/test results show whether the agent responds to the
workload instead of memorizing a phase order.

data/manifest.json records the cache capacity, sizes, and every trace's split,
seed and settings, so the simulator, environment and baselines all read the same
capacity from one place.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

# Make `workloads` importable when this file is run as a script from any folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workloads.generators import (  # noqa: E402
    PhaseSpec,
    default_mixed_schedule,
    generate_all,
    save_trace,
    split_seeds,
)


# --------------------------------------------------------------------------- #
# Mixed-phase schedules (phase order and lengths differ between splits)
# --------------------------------------------------------------------------- #
def phase(kind, fraction, write_fraction, label, **params):
    return PhaseSpec(kind, fraction, write_fraction, label, params)


TRAIN_SCHEDULE = default_mixed_schedule()  # zipf read-heavy > temporal > scan > zipf write-heavy > temporal write-heavy

VAL_SCHEDULE = [  # scan first, write-heavy before read-heavy
    phase("scan", 0.15, 0.10, "scan"),
    phase("zipf", 0.30, 0.60, "zipf-write-heavy", alpha=0.9),
    phase("temporal", 0.25, 0.20, "temporal-mixed", reuse_prob=0.85, mean_reuse_distance=15.0),
    phase("zipf", 0.30, 0.05, "zipf-read-heavy", alpha=1.1),
]

TEST_SCHEDULE = [  # starts write-heavy, scan in the middle, different lengths
    phase("temporal", 0.20, 0.50, "temporal-write-heavy", reuse_prob=0.70, mean_reuse_distance=40.0),
    phase("zipf", 0.30, 0.05, "zipf-read-heavy", alpha=1.3),
    phase("scan", 0.10, 0.10, "scan"),
    phase("temporal", 0.20, 0.30, "temporal-mixed", reuse_prob=0.85, mean_reuse_distance=15.0),
    phase("zipf", 0.20, 0.60, "zipf-write-heavy", alpha=0.7),
]


# --------------------------------------------------------------------------- #
# What each split uses. Option tuples are cycled across the split's sets.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SplitSpec:
    n_sets: int
    alphas: tuple            # Zipf skew
    reuse_distances: tuple   # temporal locality: mean reuse distance (requests)
    hot_shifts: tuple        # ((shift_points, recurring), ...)
    write_ramps: tuple       # ((start_wf, end_wf, shape, step_at), ...)
    dispersions: tuple       # ((order, switch_at), ...)
    mixed: tuple             # mixed-phase schedules


SPLITS = {
    "train": SplitSpec(
        n_sets=4,
        alphas=(0.8, 1.0, 1.2),
        reuse_distances=(10.0, 20.0, 40.0),
        hot_shifts=(((0.5,), False),),
        write_ramps=((0.05, 0.80, "linear", 0.5),),
        dispersions=(("repeated_first", 0.5),),
        mixed=(TRAIN_SCHEDULE,),
    ),
    "val": SplitSpec(
        n_sets=2,
        alphas=(0.9, 1.1),
        reuse_distances=(15.0, 30.0),
        hot_shifts=(((0.3,), False), ((0.3, 0.7), False)),
        write_ramps=((0.10, 0.70, "step", 0.4),),
        dispersions=(("dispersed_first", 0.5),),
        mixed=(VAL_SCHEDULE,),
    ),
    "test": SplitSpec(
        n_sets=2,
        alphas=(0.7, 1.3),                          # outside the training range
        reuse_distances=(8.0, 60.0),
        hot_shifts=(((0.25, 0.5, 0.75), True), ((0.6,), False)),
        write_ramps=((0.05, 0.90, "linear", 0.5), (0.80, 0.05, "linear", 0.5)),  # 2nd is reversed
        dispersions=(("repeated_first", 0.7), ("dispersed_first", 0.3)),
        mixed=(TEST_SCHEDULE,),
    ),
}


def pick(options, i):
    return options[i % len(options)]


def overrides_for(spec: SplitSpec, i: int) -> dict:
    """Per-workload keyword overrides for generate_all() for the i-th set of a split."""
    alpha = pick(spec.alphas, i)
    shift_points, recurring = pick(spec.hot_shifts, i)
    start, end, shape, step_at = pick(spec.write_ramps, i)
    order, switch_at = pick(spec.dispersions, i)
    return {
        "zipf": {"alpha": alpha},
        "temporal": {"mean_reuse_distance": pick(spec.reuse_distances, i)},
        "hot_shift": {"alpha": alpha, "shift_points": shift_points, "recurring": recurring},
        "write_ramp": {
            "alpha": alpha, "start_write_fraction": start, "end_write_fraction": end,
            "shape": shape, "step_at": step_at,
        },
        "write_dispersion": {"alpha": alpha, "order": order, "switch_at": switch_at},
        "mixed": {"phases": pick(spec.mixed, i)},
    }


# --------------------------------------------------------------------------- #
def build(out, num_requests, num_keys, capacity_ratio, base_seed, sets_per_split) -> dict:
    capacity = max(1, round(num_keys * capacity_ratio))
    if capacity >= num_keys:
        raise ValueError("capacity must be smaller than num_keys")
    seeds = split_seeds(base_seed)
    manifest = {
        "num_requests": num_requests,
        "num_keys": num_keys,
        "capacity_ratio": capacity_ratio,
        "capacity": capacity,
        "base_seed": base_seed,
        "traces": [],
    }

    for split, spec in SPLITS.items():
        n_sets = sets_per_split.get(split) or spec.n_sets
        for i in range(n_sets):
            seed = seeds[split] + i               # train / val / test never share a seed
            overrides = overrides_for(spec, i)
            traces = generate_all(num_requests, num_keys, seed, overrides=overrides)
            for name, trace in traces.items():
                rel = Path(split) / f"{name}_{i:02d}.csv"
                save_trace(trace, out / rel)
                manifest["traces"].append({
                    "split": split, "set": i, "workload": name, "seed": seed,
                    "path": rel.as_posix(), "overrides": overrides.get(name, {}),
                })

    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=asdict) + "\n"
    )
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Generate train/val/test trace sets.")
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--num-requests", type=int, default=50_000)
    p.add_argument("--num-keys", type=int, default=5_000)
    p.add_argument("--capacity-ratio", type=float, default=0.05,
                   help="cache capacity as a fraction of num_keys (default 5%%)")
    p.add_argument("--seed", type=int, default=0, help="base seed for split_seeds()")
    for split in SPLITS:
        p.add_argument(f"--{split}-sets", type=int, default=None,
                       help=f"number of {split} sets (default {SPLITS[split].n_sets})")
    args = p.parse_args(argv)

    manifest = build(
        args.out, args.num_requests, args.num_keys, args.capacity_ratio, args.seed,
        {s: getattr(args, f"{s}_sets") for s in SPLITS},
    )
    for split in SPLITS:
        n = sum(t["split"] == split for t in manifest["traces"])
        print(f"{split:5s}: {n} traces in {args.out / split}")
    print(f"capacity = {manifest['capacity']} blocks "
          f"({manifest['capacity_ratio']:.0%} of {manifest['num_keys']} keys), "
          f"{manifest['num_requests']} requests per trace")
    print(f"manifest: {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())