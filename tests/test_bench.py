import zipfile

import numpy as np
import pandas as pd
import pytest

from bench.methods import corrected, learned, linear, own, pooled, recent, table, upper, zero_groups
from bench.panel import build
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
    s = {"own": own(d, level), "class": pooled(d, level), "scaled": pooled(d, level, recent(d, 12, 0.2)), "zeros": pooled(d, level, recent(d, 2, 0.2), zero_groups(d), small=50)}
    x, _ = table(d, s)
    return {**s, "mix": corrected(d, 0.5 * s["own"] + 0.5 * s["scaled"], level, [2021]), "line": linear(d, [np.nan_to_num(s["own"]), np.nan_to_num(s["scaled"])], level, [2021], sample=3000), "ml": learned(d, x, level, [2021], trees=30)}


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


def reports(folder, change=lambda t: t):
    """Invented daily reports of 30 funds during 400 days, and empty registers."""
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2018-01-01", periods=400)
    t = pd.DataFrame([(f"{i:014d}", None, day, 1e9, 1e6, 1e6 * rng.random(), 100.0, 1.0) for i in range(30) for day in days], columns=["fund", "sub", "day", "assets", "subs", "reds", "holders", "price"])
    t = change(t.assign(sub=t["sub"].astype("string"), day=t["day"].dt.date))
    (folder / "daily").mkdir(parents=True)
    t.to_parquet(folder / "daily" / "a.parquet")
    (folder / "cad_fi.csv").write_text("CNPJ_FUNDO;CLASSE\n00.000.000/0000-01;Fundo de Renda Fixa\n")
    with zipfile.ZipFile(folder / "registro_fundo_classe.zip", "w") as z:
        z.writestr("registro_classe.csv", "CNPJ_Classe;Classificacao\n00000000000002;Multimercado\n")
    return build(folder, lines=5)


def test_the_panel_does_not_see_the_future(tmp_path):
    a = reports(tmp_path / "a")
    limit = a["days"][60].date()

    def change(t):
        late = t["day"] > limit
        t.loc[late, ["assets", "subs", "reds", "holders"]] *= 0.5
        t.loc[late, "price"] = 3.0
        return t

    b = reports(tmp_path / "b", change)
    assert np.array_equal(a["keep"][:, :61], b["keep"][:, :61])
    assert np.array_equal(a["y"][:, :60], b["y"][:, :60], equal_nan=True)
    assert not np.allclose(a["y"][:, 60], b["y"][:, 60])
    for name in a["x"]:
        assert np.array_equal(a["x"][name][:, :61], b["x"][name][:, :61], equal_nan=True), name


def test_a_closed_fund_counts(tmp_path):
    def change(t):
        day = sorted(t["day"].unique())[303]
        one = t["fund"] == f"{1:014d}"
        t.loc[one & (t["day"] == day), ["assets", "reds"]] = [0.0, 1e9]
        return t[~(one & (t["day"] > day))]

    d = reports(tmp_path / "a", change)
    assert d["y"][1, 60] == 1 and d["counts"]["closed during the 5 days, kept"] == 1
    assert np.isnan(d["y"][1, 61])


def test_subclasses_are_not_counted_twice(tmp_path):
    def change(t):
        one = t[(t["fund"] == f"{1:014d}")]
        parts = [one.assign(sub=s, assets=one["assets"] / 2, subs=one["subs"] / 2, reds=one["reds"] / 2, holders=50.0) for s in "AB"]
        return pd.concat([t, *parts])

    a, b = reports(tmp_path / "a"), reports(tmp_path / "b", change)
    assert np.allclose(a["y"], b["y"], equal_nan=True) and np.allclose(a["x"]["log_assets"], b["x"]["log_assets"], equal_nan=True)
    assert b["counts"]["structure"]["fund_days_with_total_and_subclasses"] == 400


def test_no_limit_above_everything(d):
    d["y"][:20] = 1
    assert all(np.nanmax(q) <= 1 for q in forecasts(d, 0.99).values())


def test_a_pretrained_model_never_sees_the_future(d):
    from bench.zero_shot import run

    seen = []

    def last_values(past):
        seen.append(past.shape[1])
        return np.stack([np.nanmax(past[:, -50:], 1), np.nanmax(past, 1)], -1)

    columns = [100, 103, 150]
    before, n, _ = run(d, last_values, columns)
    assert seen == columns and n == 3 * len(d["y"])
    d["y"] = d["y"].copy()
    d["y"][:, 100:] = 0.9
    after, _, _ = run(d, last_values, columns)
    assert np.array_equal(before[:, 100], after[:, 100]) and not np.array_equal(before[:, 103], after[:, 103])
    assert np.isnan(before[:, 101]).all()
