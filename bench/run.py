"""python -m bench.run <folder> development|final"""
import json
import sys
import time

import numpy as np

from .methods import LEVELS, learned, own, pooled, recent, table
from .panel import CLASSES, build
from .score import by_date, gain, loss

PERIODS = {"development": (2020, 2023), "final": (2024, 2026)}
HALF_LIVES, SHARES = (4, 12, 26), (0.05, 0.2, 0.5)
TREES = {"small": dict(leaves=15, trees=200), "middle": dict(leaves=31, trees=300), "big": dict(leaves=63, trees=500)}
FROZEN = None  # filled in a commit, before the final test


def report(d, forecasts, level, base, mask):
    y = d["y"]
    rows = {}
    ref = by_date(loss(y, forecasts[base], level), mask)[mask.any(0)]
    crisis = mask & np.asarray((d["days"] >= "2020-02-20") & (d["days"] <= "2020-04-15"))
    for name, q in forecasts.items():
        l = by_date(loss(y, q, level), mask)[mask.any(0)]
        above = y > q
        g = gain(l, ref)
        rows[name] = {"loss": 1e4 * l.sum() / mask.sum(), "above": 100 * above[mask].mean(), "gain": g[0], "low": g[1], "high": g[2],
                      "above_march_2020": 100 * above[crisis].mean() if crisis.any() else None,
                      "above_by_class": {c: round(100 * float(above[mask & (d["klass"] == k)[:, None]].mean()), 2) for k, c in enumerate(CLASSES) if (mask & (d["klass"] == k)[:, None]).any()}}
        r = rows[name]
        print(f"{level:.0%} {name:34s} loss {r['loss']:7.3f}  above {r['above']:5.2f} %  gain {g[0]:6.2f} % [{g[1]:6.2f}, {g[2]:6.2f}]  March 2020 {r['above_march_2020'] or float('nan'):5.2f}  {r['above_by_class']}", flush=True)
    return rows


def main(folder, period):
    t = time.time()
    d = build(folder)
    print(json.dumps(d["counts"], indent=1), d["y"].shape, f"{time.time() - t:.0f} s", flush=True)
    a, b = PERIODS[period]
    years = range(a, b + 1)
    mask = d["keep"] & ~np.isnan(d["y"]) & np.asarray((d["days"].year >= a) & (d["days"].year <= b))
    if period == "development":
        found = {}
        for h in HALF_LIVES:
            for s in SHARES:
                q = pooled(d, 0.95, recent(d, h, s))
                found[h, s] = loss(d["y"], q, 0.95)[mask].mean() * 1e4
        print("scaled class, 95 % loss by (half life, share):", {k: round(float(v), 3) for k, v in found.items()}, flush=True)
        (h, s), sizes = min(found, key=found.get), TREES
    else:
        h, s = FROZEN["scale"]
        sizes = {FROZEN["trees"]: TREES[FROZEN["trees"]]}
    scale = recent(d, h, s)
    simple = {lv: {"Fund alone": own(d, lv), "Class": pooled(d, lv), "Class, scaled by the fund": pooled(d, lv, scale)} for lv in LEVELS}
    print(f"simple methods, {time.time() - t:.0f} s", flush=True)
    mask &= np.all([~np.isnan(q) for f in simple.values() for q in f.values()], axis=0)
    x, names = table(d, {f"{n} {lv}": q for lv in LEVELS for n, q in simple[lv].items()})
    out = {"counts": d["counts"], "settings": [h, s], "forecasts": int(mask.sum()), "dates": int(mask.any(0).sum()), "columns": names}
    print("forecasts scored", out["forecasts"], "dates", out["dates"], flush=True)
    for lv in LEVELS:
        f = dict(simple[lv])
        for name, size in sizes.items():
            f[f"Machine learning, {name}"] = learned(d, x, lv, years, **size)
            print(f"{lv} {name}, {time.time() - t:.0f} s", flush=True)
        out[str(lv)] = report(d, f, lv, "Class, scaled by the fund", mask)
    json.dump(out, open(f"{folder}/{period}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
