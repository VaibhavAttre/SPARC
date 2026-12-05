import numpy as np
import pandas as pd
import pytest

from workloads.generate_splits import SPLITS, main

from workloads.generators import (
    TRACE_COLUMNS,
    generate_all,
    generate_zipf,
    load_trace,
    save_traces,
)

SMALL = ["--num-requests", "300", "--num-keys", "100", "--capacity-ratio", "0.1",
         "--train-sets", "2", "--val-sets", "1", "--test-sets", "1"]


def test_all_workloads_generate_valid_small_traces():
    traces = generate_all(num_requests=500, num_keys=50, seed=1)
    assert len(traces) == 7
    for name, t in traces.items():
        assert list(t.columns) == TRACE_COLUMNS, name
        assert len(t) == 500, name
        assert set(t["op"]) <= {"R", "W"}, name
        assert (np.diff(t["timestamp"]) > 0).all(), name


def test_same_seed_gives_same_trace():
    a = generate_zipf(num_requests=200, seed=3)
    b = generate_zipf(num_requests=200, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_small_trace_files_round_trip(tmp_path):
    traces = generate_all(num_requests=100, num_keys=20, seed=2, only=["zipf", "scan", "mixed"])
    save_traces(traces, tmp_path)
    for name, t in traces.items():
        pd.testing.assert_frame_equal(load_trace(tmp_path / f"{name}.csv"), t)


def test_bad_arguments_are_rejected():
    with pytest.raises(ValueError):
        generate_zipf(write_fraction=2.0)

def run(out):
    assert main(["--out", str(out), *SMALL]) == 0


def test_writes_every_workload_for_every_split(tmp_path):
    run(tmp_path)
    assert len(list((tmp_path / "train").glob("*.csv"))) == 14
    assert len(list((tmp_path / "val").glob("*.csv"))) == 7
    assert len(list((tmp_path / "test").glob("*.csv"))) == 7

def test_same_arguments_give_identical_files(tmp_path):
    run(tmp_path / "a")
    run(tmp_path / "b")
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*.csv"))
    assert files
    for f in files:
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()


def test_validation_and_test_hold_out_structure_from_training():
    train = SPLITS["train"]
    for name in ("val", "test"):
        spec = SPLITS[name]
        assert not set(spec.alphas) & set(train.alphas)
        assert not set(spec.hot_shifts) & set(train.hot_shifts)
        assert not set(spec.write_ramps) & set(train.write_ramps)
        assert not set(spec.dispersions) & set(train.dispersions)
        assert [p.label for p in spec.mixed[0]] != [p.label for p in train.mixed[0]]
    assert min(SPLITS["test"].alphas) < min(train.alphas)
    assert max(SPLITS["test"].alphas) > max(train.alphas)