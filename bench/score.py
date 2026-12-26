"""Quantile loss, share above the limit, and an uncertainty that keeps the funds of a same date together."""
import numpy as np


def loss(y, q, level):
    return np.where(y > q, level * (y - q), (1 - level) * (q - y))


def by_date(values, mask):
    return np.where(mask, values, 0).sum(0)


def gain(new, base, block=8, draws=4000, seed=1):
    """Percent of loss removed against the base, with a 95 % interval. new and base: total loss of each date."""
    n = len(new)
    rng = np.random.default_rng(seed)
    start = rng.integers(0, n, (draws, -(-n // block)))
    i = ((start[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    g = 100 * (1 - new[i].sum(1) / base[i].sum(1))
    return 100 * (1 - new.sum() / base.sum()), *np.percentile(g, [2.5, 97.5])


def gain_funds(new, base, draws=1000, seed=1):
    """The same gain, but the uncertainty comes from the funds. new and base: total loss of each fund."""
    i = np.random.default_rng(seed).integers(0, len(new), (draws, len(new)))
    return np.percentile(100 * (1 - new[i].sum(1) / base[i].sum(1)), [2.5, 97.5])
