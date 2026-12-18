"""Checks for the pre-specified inference in src/13_final_test.py."""
import importlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
final = importlib.import_module("13_final_test")


def series(values):
    ts = pd.date_range("2024-12-24", periods=48, freq="h")
    return pd.Series(values, index=ts)


def test_constant_difference():
    d = series(np.full(48, 0.5))
    means, centred = final.paired_bootstrap(d, 6, 500, np.random.default_rng(42))
    assert np.allclose(means, 0.5)
    assert np.allclose(centred, 0.0)


def test_ci_covers_mean_and_null_p():
    rng = np.random.default_rng(0)
    d = series(rng.normal(0.0, 1.0, 48))
    means, centred = final.paired_bootstrap(d, 6, 2000, np.random.default_rng(42))
    lo, hi = np.percentile(means, [2.5, 97.5])
    assert lo <= d.mean() <= hi
    p = (1 + int((np.abs(centred) >= abs(d.mean())).sum())) / 2001
    assert p > 0.05  # pure noise around 0 should not look significant


def test_clear_effect_is_significant():
    rng = np.random.default_rng(1)
    d = series(2.0 + rng.normal(0.0, 0.5, 48))
    means, centred = final.paired_bootstrap(d, 6, 2000, np.random.default_rng(42))
    p = (1 + int((np.abs(centred) >= abs(d.mean())).sum())) / 2001
    assert p < 0.01
    assert np.percentile(means, 2.5) > 0


def test_blocks_stay_within_a_day():
    # day 1 all 1, day 2 all 3: every resample must keep 24 values from each day -> mean exactly 2
    d = series(np.r_[np.ones(24), np.full(24, 3.0)])
    for block in (3, 6, 12):
        means, _ = final.paired_bootstrap(d, block, 200, np.random.default_rng(42))
        assert np.allclose(means, 2.0)
