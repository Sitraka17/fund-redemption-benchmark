"""python -m bench.run <folder> development|final"""
import json
import sys
import time

import numpy as np

from .methods import LEVELS, corrected, learned, own, pooled, recent, table
from .panel import CLASSES, build
from .score import by_date, gain, loss

PERIODS = {"development": (2020, 2023), "final": (2024, 2026)}
HALF_LIVES, SHARES = (4, 12, 26), (0.05, 0.2, 0.5)
WEIGHTS = (0.3, 0.5, 0.7)
TREES = {"small": dict(leaves=15, trees=200), "middle": dict(leaves=31, trees=300), "big": dict(leaves=63, trees=500)}
FROZEN = None  # filled in a commit, before the final test


def where(d, new, base, level, mask):
    """Is the gain everywhere, or only in a few funds?"""
    y, k = d["y"], np.arange(d["y"].shape[1])
    a, b = np.where(mask, loss(y, new, level), 0), np.where(mask, loss(y, base, level), 0)
    show = lambda title, m: print(f"  {title:28s} gain {100 * (1 - (a * m).sum() / max((b * m).sum(), 1e-12)):6.2f} %   above {100 * (y > new)[mask & m].mean():5.2f} %   part of the loss {100 * (b * m).sum() / b.sum():5.1f} %", flush=True)
    for c, name in enumerate(CLASSES):
        show(name, np.repeat((d["klass"] == c)[:, None], len(k), 1))
    for year in np.unique(d["days"].year[mask.any(0)]):
        show(str(year), np.repeat(np.asarray(d["days"].year == year)[None], len(y), 0))
    size, zero = d["x"]["log_assets"], np.nan_to_num(np.nanmean(np.where(mask, y == 0, np.nan), 1))
    cut = np.nanquantile(size[mask], [1 / 3, 2 / 3])
    show("small funds", size <= cut[0]), show("large funds", size > cut[1])
    show("funds often at zero", np.repeat((zero > 0.5)[:, None], len(k), 1))
    show("funds rarely at zero", np.repeat((zero <= 0.1)[:, None], len(k), 1))
    n = mask.sum(1)
    fa, fb = a.sum(1)[n >= 20] / n[n >= 20], b.sum(1)[n >= 20] / n[n >= 20]
    order = np.argsort(-b.sum(1))[: max(1, len(y) // 100)]
    rest = np.ones(y.shape, bool)
    rest[order] = False
    show("without the 1 % heaviest", rest)
    print(f"  funds where the loss is lower: {100 * (fa < fb).mean():.1f} % of {len(fa)}; mean gain when each fund counts the same: {100 * np.mean(1 - fa / np.maximum(fb, 1e-9)):.2f} %, median {100 * np.median(1 - fa / np.maximum(fb, 1e-9)):.2f} %", flush=True)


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
    for lv in LEVELS:  # a fair chance for the simple rules: mix them, with the same correction as machine learning
        f = simple[lv]
        for w in WEIGHTS if period == "development" else [FROZEN["weight"]]:
            f[f"Mix, {w:.0%} fund alone"] = corrected(d, w * f["Fund alone"] + (1 - w) * f["Class, scaled by the fund"], lv, years)
    print(f"simple methods, {time.time() - t:.0f} s", flush=True)
    mask &= np.all([~np.isnan(q) for f in simple.values() for q in f.values()], axis=0)
    x, names = table(d, {f"{n} {lv}": q for lv in LEVELS for n, q in simple[lv].items() if not n.startswith("Mix")})
    out = {"counts": d["counts"], "settings": [h, s], "forecasts": int(mask.sum()), "dates": int(mask.any(0).sum()), "columns": names}
    print("forecasts scored", out["forecasts"], "dates", out["dates"], flush=True)
    for lv in LEVELS:
        f = dict(simple[lv])
        for name, size in sizes.items():
            f[f"Machine learning, {name}"] = learned(d, x, lv, years, **size)
            print(f"{lv} {name}, {time.time() - t:.0f} s", flush=True)
        best = min(simple[lv], key=lambda n: loss(d["y"], simple[lv][n], lv)[mask].mean())
        if period == "development":
            plain = [i for i, n in enumerate(names) if n.startswith(("mean_", "Fund alone", "Class"))]
            f["Machine learning, history only"] = learned(d, x[..., plain], lv, years, **TREES["small"])
        out[str(lv)] = report(d, f, lv, best, mask)
        print(f"best simple method: {best}. Machine learning, {name}, by group:", flush=True)
        where(d, f[f"Machine learning, {name}"], f[best], lv, mask)
    json.dump(out, open(f"{folder}/{period}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
