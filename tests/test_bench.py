import numpy as np
import pandas as pd
import pytest

from bench.methods import corrected, learned, own, pooled, recent, table, upper
from bench.score import gain, loss


@pytest.fixture
def d():
    rng = np.random.default_rng(2)
    shape = (300, 210)
    size = rng.lognormal(-5, 1, (300, 1))
    y = np.clip(size * rng.lognormal(0, 1, shape) * (rng.random(shape) < 0.6), 0, 1).astype("float32")
    y[rng.random(shape) < 0.02] = np.nan
    return {"y": y, "keep": np.ones(shape, bool), "klass": rng.integers(0, 3, 300), "days": pd.date_range("2018-01-01", periods=210, freq="7D"), "x": {"subs_5": rng.random(shape).astype("float32")}}


def forecasts(d, level=0.95):
    s = {"own": own(d, level), "class": pooled(d, level), "scaled": pooled(d, level, recent(d, 12, 0.2))}
    x, _ = table(d, s)
    return {**s, "mix": corrected(d, 0.5 * s["own"] + 0.5 * s["scaled"], level, [2021]), "ml": learned(d, x, level, [2021], trees=30)}


def test_nobody_sees_the_future(d):
    k = np.flatnonzero(d["days"].year == 2021)[0]
    before = forecasts(d)
    d["y"] = d["y"].copy()
    d["y"][:, k:] = 0.9
    after = forecasts(d)
    for name in before:
        assert np.array_equal(before[name][:, : k + 1], after[name][:, : k + 1], equal_nan=True), name
    assert not np.allclose(before["own"][:, k + 5], after["own"][:, k + 5])  # the test can fail


def test_share_above_is_near_the_target(d):
    c = d["days"].year == 2021
    for name, q in forecasts(d).items():
        v = d["y"][:, c]
        ok = ~np.isnan(v)
        assert 3 < 100 * (v > q[:, c])[ok].mean() < 7.5, name


def test_quantile():
    v = np.r_[np.arange(1, 100), np.nan]
    assert upper(v[None], 0.95)[0] == 95
    assert np.isnan(upper(np.full((1, 3), np.nan), 0.95)[0])


def test_loss_is_lowest_at_the_true_quantile():
    y = np.random.default_rng(1).exponential(size=200_000)
    best = -np.log(0.05)
    assert loss(y, best, 0.95).mean() < min(loss(y, 0.8 * best, 0.95).mean(), loss(y, 1.2 * best, 0.95).mean())


def test_gain():
    base = np.random.default_rng(1).random(200) + 1
    g, low, high = gain(0.9 * base, base)
    assert g == pytest.approx(10) and low == pytest.approx(10) and high == pytest.approx(10)
