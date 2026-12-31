"""python -m bench.zero_shot <folder> <model> <first day> <last day> <part> <parts>

Pretrained forecasting models, used as they are. For each forecast day the model reads the past
redemptions of the fund, nothing else, and gives its own 95 % and 99 % limit for the next period.
"""
import sys
import time

import numpy as np

from .methods import LEVELS
from .panel import build

BATCH = 256
PINNED = {"timestral": "a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff"}  # commit of github.com/mistralai/timestral


def numbers(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


def chronos(name):
    from chronos import Chronos2Pipeline, Chronos3Pipeline

    pipe = (Chronos2Pipeline if "chronos-2" in name else Chronos3Pipeline).from_pretrained(name, device_map="cpu")

    def forecast(past):
        q, _ = pipe.predict_quantiles(list(past), prediction_length=1, quantile_levels=list(LEVELS), batch_size=BATCH)
        return np.stack([numbers(a)[0, 0] for a in q])

    return forecast


def timestral(name):
    from timestral import TimestralForecaster

    model = TimestralForecaster.from_pretrained(name)

    def forecast(past):
        out = []
        for i in range(0, len(past), BATCH):
            f = model.forecast(past[i:i + BATCH], prediction_length=1)
            out.append(np.stack([numbers(f.quantile(level)).reshape(-1) for level in LEVELS], -1))
        return np.concatenate(out)

    return forecast


def load(name):
    return timestral(name) if "Timestral" in name else chronos(name)


def main(folder, name, first, last, part, parts):
    from huggingface_hub import model_info

    d = build(folder)
    y, days = d["y"], d["days"]
    columns = [k for k in np.flatnonzero((days >= first) & (days <= last)) if k % parts == part]
    forecast = load(name)
    out = np.full((*y.shape, len(LEVELS)), np.nan, "float32")
    start, n = time.time(), 0
    for k in columns:
        rows = np.flatnonzero(d["keep"][:, k] & ~np.isnan(y[:, :k]).all(1))
        # only the columns before k: the model never sees the period it forecasts
        out[rows, k] = forecast(y[rows, :k])
        n += len(rows)
        print(f"{days[k].date()} {len(rows)} funds, {n / (time.time() - start):.0f} forecasts a second", flush=True)
    file = f"{folder}/zero_shot_{name.split('/')[1]}_{part}.npz"
    np.savez_compressed(file, q=out[:, columns], columns=columns, model=name, revision=model_info(name).sha, seconds=time.time() - start, forecasts=n,
                        panel=[y.shape[0], y.shape[1], float(np.nansum(y))])
    print(file, n, "forecasts", round(time.time() - start), "s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
