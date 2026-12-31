"""python -m bench.zero_shot <folder> <model> <first day> <last day> <part> <parts>

Pretrained forecasting models, used as they are. For each forecast day the model reads the past
redemptions of the fund, nothing else, and gives its own 95 % and 99 % limit for the next period.
"""
import hashlib
import sys
import time

import numpy as np

from .methods import LEVELS
from .panel import build

BATCH = 256
# the weights used for the table of 31 December 2026
REVISIONS = {
    "amazon/chronos-2": "915ec4364a8c2ad819c5cbfaf17fb092943969b0",
    "amazon/chronos-3-mini": "beab35ff4ac40b6a0c1c814cc2911c87af64cc2f",
    "amazon/chronos-3-small": "970fce788f2d59b637d65c748afc6e6ee580a14c",
    "amazon/chronos-3-tiny": "54f1ce6f9b179e4d276c025ba91ccb17c93df235",
    "mistralai/Timestral-123M": "5a147287addda85f6acd8da3fb8858fe9af7e8f7",
    "mistralai/Timestral-209M": "9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
    "mistralai/Timestral-28M": "49b26409ac87b5935539a5d8ffe7f397b720db47",
    "mistralai/Timestral-5M": "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f",
}


def numbers(t):
    return t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)


def chronos(name):
    from chronos import Chronos2Pipeline, Chronos3Pipeline

    pipe = (Chronos2Pipeline if "chronos-2" in name else Chronos3Pipeline).from_pretrained(name, device_map="cpu", revision=REVISIONS.get(name))

    def forecast(past):
        q, _ = pipe.predict_quantiles(list(past), prediction_length=1, quantile_levels=list(LEVELS), batch_size=BATCH)
        return np.stack([numbers(a)[0, 0] for a in q])

    return forecast


def timestral(name):
    from timestral import TimestralForecaster

    model = TimestralForecaster.from_pretrained(name, revision=REVISIONS.get(name))

    def forecast(past):
        out = []
        for i in range(0, len(past), BATCH):
            f = model.forecast(past[i:i + BATCH], prediction_length=1)
            out.append(np.stack([numbers(f.quantile(level)).reshape(-1) for level in LEVELS], -1))
        return np.concatenate(out)

    return forecast


def load(name):
    return timestral(name) if "Timestral" in name else chronos(name)


def fingerprint(d):
    """The same text only if the panel is exactly the same."""
    return hashlib.sha256(d["keep"].tobytes() + np.nan_to_num(d["y"], nan=-1).tobytes()).hexdigest()


def run(d, forecast, columns, say=lambda *a: None):
    """One limit per level for each fund kept, on each forecast day of the list."""
    y = d["y"]
    out = np.full((*y.shape, len(LEVELS)), np.nan, "float32")
    start, n = time.time(), 0
    for k in columns:
        rows = np.flatnonzero(d["keep"][:, k] & ~np.isnan(y[:, :k]).all(1))
        # only the columns before k: the model never sees the period it forecasts
        out[rows, k] = forecast(y[rows, :k])
        n += len(rows)
        say(f"{d['days'][k].date()} {len(rows)} funds, {n / (time.time() - start):.0f} forecasts a second")
    return out, n, time.time() - start


def main(folder, name, first, last, part, parts):
    d = build(folder)
    y, days = d["y"], d["days"]
    columns = [k for k in np.flatnonzero((days >= first) & (days <= last)) if k % parts == part]
    out, n, seconds = run(d, load(name), columns, lambda *a: print(*a, flush=True))
    file = f"{folder}/zero_shot_{name.split('/')[1]}_{part}.npz"
    np.savez_compressed(file, q=out[:, columns], columns=np.asarray(columns, int), model=name, revision=REVISIONS.get(name, "not pinned"), seconds=seconds, forecasts=n,
                        panel=[y.shape[0], y.shape[1], float(np.nansum(y))], exact=fingerprint(d), part=[part, parts], days=[first, last])
    print(file, n, "forecasts", round(seconds), "s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
