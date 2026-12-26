"""The four methods. For the column k (one forecast day), only the columns before k of y are known."""
import lightgbm as lgb
import numpy as np

LEVELS = (0.95, 0.99)
YEAR = 50  # forecast days in one year


def upper(values, level):
    """Quantile of each line, careful with small samples; NaN when nothing is known."""
    v = np.sort(values, axis=-1)
    n = (~np.isnan(v)).sum(axis=-1)
    i = np.clip(np.ceil(level * (n + 1)).astype(int) - 1, 0, np.maximum(n - 1, 0))
    return np.where(n > 0, np.take_along_axis(v, i[..., None], -1)[..., 0], np.nan)


def own(d, level, window=2 * YEAR):
    y, out = d["y"], np.full(d["y"].shape, np.nan, "float32")
    for k in range(20, y.shape[1]):
        out[:, k] = upper(y[:, max(0, k - window):k], level)
    return out


def pooled(d, level, scale=None, window=YEAR):
    """Quantile of all the funds of the class in the last year, times the scale of the fund."""
    y, out = d["y"], np.full(d["y"].shape, np.nan, "float32")
    s = np.ones_like(y) if scale is None else scale
    r = np.where(d["keep"], y / s, np.nan)
    for k in range(YEAR, y.shape[1]):
        for c in np.unique(d["klass"]):
            g = d["klass"] == c
            out[g, k] = upper(r[g, max(0, k - window):k].reshape(1, -1), level)[0] * s[g, k]
    return out


def recent(d, half_life, share):
    """Recent redemptions of the fund, mixed with the mean of its class so that it is never zero."""
    y, a = d["y"], 0.5 ** (1 / half_life)
    out = np.full(y.shape, np.nan, "float32")
    top, low = np.zeros(len(y)), np.zeros(len(y))
    for k in range(1, y.shape[1]):
        v = y[:, k - 1]
        ok = ~np.isnan(v)
        top, low = a * top + np.where(ok, v, 0), a * low + ok
        mine = np.divide(top, low, out=np.full(len(y), np.nan), where=low > 0)
        for c in np.unique(d["klass"]):
            g = d["klass"] == c
            use = g & d["keep"][:, k - 1] & (low > 0)
            m = max(mine[use].mean(), 1e-5) if use.any() else np.nan
            out[g, k] = (1 - share) * np.where(np.isnan(mine[g]), m, mine[g]) + share * m
    return out


def corrected(d, q, level, years, calibration=26):
    """The correction given to machine learning, for a simple forecast."""
    y, out = d["y"], np.full(d["y"].shape, np.nan, "float32")
    for year in years:
        now = np.flatnonzero(d["days"].year == year)
        cal = np.arange(now[0] - calibration, now[0])
        ok = d["keep"][:, cal] & ~np.isnan(y[:, cal]) & ~np.isnan(q[:, cal])
        factor = upper((y[:, cal][ok] / np.maximum(q[:, cal][ok], 1e-4))[None], level)[0]
        out[:, now] = np.clip(np.maximum(q[:, now], 1e-4) * factor, 0, 1)
    return out


def table(d, simple):
    """What the machine learning can see on the forecast day."""
    y = d["y"]
    x = dict(d["x"])
    for w in (1, 4, 12, 50):
        with np.errstate(invalid="ignore"):
            c = np.cumsum(np.nan_to_num(y), 1, dtype="float64")
            n = np.cumsum(~np.isnan(y), 1)
        lag = lambda m: np.pad(m, ((0, 0), (1, 0)))[:, :-1]
        old = lambda m: np.pad(m, ((0, 0), (w + 1, 0)))[:, : m.shape[1]]
        s, q = lag(c) - old(c), lag(n) - old(n)
        x[f"mean_{w}"] = np.divide(s, q, out=np.full(y.shape, np.nan), where=q > 0)
    x["class"] = np.repeat(d["klass"][:, None], y.shape[1], 1)
    x["week_of_month"] = np.repeat(((d["days"].day - 1) // 7).to_numpy()[None], len(y), 0)
    x["month"] = np.repeat(d["days"].month.to_numpy()[None], len(y), 0)
    x.update(simple)
    return np.stack([np.asarray(v, "float32") for v in x.values()], -1), list(x)


def learned(d, x, level, years, leaves=31, trees=300, calibration=26, history=3 * YEAR):
    """One model a year, trained on the past, then corrected on the last 6 months before the year."""
    y, out = d["y"], np.full(d["y"].shape, np.nan, "float32")
    ok = d["keep"] & ~np.isnan(y)
    for year in years:
        now = np.flatnonzero(d["days"].year == year)
        k = now[0]
        fit, cal = np.zeros(y.shape[1], bool), np.zeros(y.shape[1], bool)
        fit[max(0, k - calibration - history):k - calibration], cal[k - calibration:k] = True, True
        a, b = ok & fit, ok & cal
        m = lgb.LGBMRegressor(objective="quantile", alpha=level, num_leaves=leaves, n_estimators=trees, learning_rate=0.05, min_child_samples=200, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, n_jobs=4, random_state=1, verbose=-1)
        m.fit(x[a], y[a])
        ratio = y[b] / np.maximum(m.predict(x[b]), 1e-4)
        factor = upper(ratio[None], level)[0]
        c = d["keep"] & np.isin(np.arange(y.shape[1]), now)
        out[c] = np.clip(np.maximum(m.predict(x[c]), 1e-4) * factor, 0, 1)
    return out
