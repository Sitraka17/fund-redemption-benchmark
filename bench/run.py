"""python -m bench.run <folder> development|rehearsal|final"""
import itertools
import json
import sys
import time

import numpy as np
from joblib import Parallel, delayed

from .methods import LEVELS, corrected, learned, linear, own, pooled, recent, table, zero_groups
from .panel import CLASSES, build
from .score import by_date, gain, gain_funds, loss

# years where the settings are chosen, years of the score
PERIODS = {"development": ((2020, 2023), (2020, 2023)), "rehearsal": ((2020, 2021), (2022, 2023)), "final": (None, (2024, 2026))}
HALF_LIVES, SHARES, GROUPS = (1, 2, 4, 12, 26), (0.05, 0.2, 0.5), ("class", "class and zeros")
WEIGHTS = (0, 0.3, 0.5, 0.7, 1)
TREES = {"small": dict(leaves=15, trees=200), "middle": dict(leaves=31, trees=300), "big": dict(leaves=63, trees=500)}
# chosen on 2020 to 2023, written before the final test
FROZEN = {
    0.95: {"scale": (4, 0.05, "class and zeros"), "base": "Mix, 30% fund alone", "trees": "big"},
    0.99: {"scale": (12, 0.2, "class and zeros"), "base": "Mix, 30% fund alone", "trees": "small"},
}


def mean_loss(d, q, level, mask):
    return float(loss(d["y"], q, level)[mask].mean() * 1e4)


def line(d, name, q, base, level, mask):
    y, dates = d["y"], mask.any(0)
    a, b = np.where(mask, loss(y, q, level), 0), np.where(mask, loss(y, base, level), 0)
    g = {block: gain(a.sum(0)[dates], b.sum(0)[dates], block) for block in (4, 8, 26)}
    f = gain_funds(a.sum(1)[mask.any(1)], b.sum(1)[mask.any(1)])
    r = {"loss": mean_loss(d, q, level, mask), "above": 100 * (y > q)[mask].mean(), "gain": g[8][0], "interval": g[8][1:], "interval_4": g[4][1:], "interval_26": g[26][1:], "interval_funds": list(f)}
    print(f"{level:.0%} {name:40s} loss {r['loss']:7.3f}  above {r['above']:5.2f} %  gain {r['gain']:6.2f} %  dates [{g[8][1]:.2f}, {g[8][2]:.2f}]  long blocks [{g[26][1]:.2f}, {g[26][2]:.2f}]  funds [{f[0]:.2f}, {f[1]:.2f}]", flush=True)
    return r


def where(d, new, base, level, mask, scale):
    """Is the gain everywhere, or only in a few funds or a few dates?"""
    y, days = d["y"], d["days"]
    a, b = np.where(mask, loss(y, new, level), 0), np.where(mask, loss(y, base, level), 0)
    out = {}

    def show(title, m):
        m = np.broadcast_to(m, y.shape)
        both = mask & m
        if both.any():
            out[title] = {"gain": 100 * (1 - (a * m).sum() / max((b * m).sum(), 1e-12)), "above": 100 * (y > new)[both].mean(), "above_base": 100 * (y > base)[both].mean(), "part_of_loss": 100 * (b * m).sum() / b.sum(), "forecasts": int(both.sum())}
            r = out[title]
            print(f"  {title:34s} gain {r['gain']:7.2f} %  above {r['above']:6.2f} %  base above {r['above_base']:6.2f} %  part of the loss {r['part_of_loss']:5.1f} %  n {r['forecasts']}", flush=True)

    for c, name in enumerate(CLASSES):
        show(name, (d["klass"] == c)[:, None])
    for year in np.unique(days.year[mask.any(0)]):
        show(str(year), np.asarray(days.year == year)[None])
    show("20 February to 15 April 2020", np.asarray((days >= "2020-02-20") & (days <= "2020-04-15"))[None])
    size = d["x"]["log_assets"]
    cut = np.nanquantile(size[mask], [1 / 3, 2 / 3])
    show("small funds", size <= cut[0]), show("large funds", size > cut[1])
    zero = zero_groups(d) % 4
    for g, name in enumerate(["zero redemption: under 10 %", "zero redemption: 10 to 50 %", "zero redemption: 50 to 90 %", "zero redemption: above 90 %"]):
        show(name, zero == g)
    following = days + np.timedelta64(7, "D")
    show("month end in the 5 days", np.asarray(days.month != following.month)[None])
    show("tax days, end of May and November", np.asarray((days.month != following.month) & np.isin(days.month, (5, 11)))[None])
    show("without the tax days", ~np.asarray((days.month != following.month) & np.isin(days.month, (5, 11)))[None])
    show("everything redeemed (100 %)", y >= 1), show("without them", y < 1)
    show("pending money above 1 %", d["x"]["pending"] > 0.01), show("no pending money", ~(d["x"]["pending"] > 0.01))
    rest = np.ones((len(y), 1), bool)
    rest[np.argsort(-b.sum(1))[: len(y) // 100]] = False
    show("without the 1 % heaviest funds", rest)
    s = np.maximum(scale, 1e-4)
    n = mask.sum(1) >= 20
    out["same weight for each fund"] = 100 * (1 - np.nansum(a / s) / np.nansum(b / s))
    out["funds with a lower loss"] = 100 * float((a.sum(1) < b.sum(1))[n].mean())
    print(f"  loss divided by the usual redemptions of the fund: gain {out['same weight for each fund']:.2f} %; funds with a lower loss: {out['funds with a lower loss']:.1f} %", flush=True)
    miss = d["missing"] & np.isin(np.arange(y.shape[1]), np.flatnonzero(mask.any(0)))
    out["above if all missing were above"] = 100 * ((y > new)[mask].sum() + miss.sum()) / (mask.sum() + miss.sum())
    print(f"  missing forecasts {miss.sum()}; share above if they were all above: {out['above if all missing were above']:.2f} %", flush=True)
    return out


def main(folder, period):
    t = time.time()
    say = lambda *a: print(f"[{time.time() - t:4.0f} s]", *a, flush=True)
    d = build(folder)
    say(json.dumps(d["counts"], indent=1, default=float), d["y"].shape)
    choice, (a, b) = PERIODS[period]
    first = choice[0] if choice else a
    years = range(first, b + 1)
    known = d["keep"] & ~np.isnan(d["y"])
    between = lambda u, v: np.asarray((d["days"].year >= u) & (d["days"].year <= v))
    ok = known & (np.arange(d["y"].shape[1]) >= 60)
    zeros = zero_groups(d)
    p = np.nan_to_num(d["x"]["pending"])
    m = known & between(first, b)
    say(f"pending money: {100 * (p > 0.01)[m].mean():.1f} % of the forecasts above 1 %; mean redemption after it {100 * d['y'][m & (p > 0.01)].mean():.2f} %, else {100 * d['y'][m & (p <= 0.01)].mean():.2f} %")
    out = {"counts": d["counts"], "settings": {}}
    for lv in LEVELS:
        pick = ok & between(*choice) if choice else None
        if choice:
            def one(c):
                h, s, g = c
                return mean_loss(d, np.nan_to_num(pooled(d, lv, recent(d, h, s), zeros if g == GROUPS[1] else None), nan=1), lv, pick)

            tries = list(itertools.product(HALF_LIVES, SHARES, GROUPS))
            grid = dict(zip(tries, Parallel(4)(delayed(one)(c) for c in tries)))
            h, s, g = min(grid, key=grid.get)
            say(f"{lv:.0%} scaled rules:", {k: round(v, 2) for k, v in sorted(grid.items(), key=lambda i: i[1])[:4]})
        else:
            h, s, g = FROZEN[lv]["scale"]
        scale = recent(d, h, s)
        alone, klass, scaled = own(d, lv), pooled(d, lv), pooled(d, lv, scale, zeros if g == GROUPS[1] else None)
        raw = {"Fund alone": alone, "Class": klass, "Scaled": scaled}
        rules = dict(raw)
        for w in WEIGHTS:
            mix = w * alone + (1 - w) * scaled
            rules[f"Mix, {w:.0%} fund alone"] = corrected(d, mix, lv, years)
            rules[f"Mix, {w:.0%} fund alone, plus pending"] = corrected(d, mix + p, lv, years)
        x, names = table(d, raw)
        base = min(rules, key=lambda n: mean_loss(d, np.nan_to_num(rules[n], nan=1), lv, pick)) if choice else FROZEN[lv]["base"]
        f = dict(rules)
        plain = [i for i, n in enumerate(names) if n.startswith("mean_") or n in raw]
        f["Straight line on the simple forecasts"] = linear(d, [np.nan_to_num(x[..., i]) for i in plain], lv, years)
        say(f"{lv:.0%} simple rules ready")
        for name in TREES if choice else [FROZEN[lv]["trees"]]:
            f[f"Machine learning, {name}"] = learned(d, x, lv, years, **TREES[name])
        ml = min((n for n in f if n.startswith("Machine")), key=lambda n: mean_loss(d, np.nan_to_num(f[n], nan=1), lv, pick)) if choice else f"Machine learning, {FROZEN[lv]['trees']}"
        size = TREES[ml.split(", ")[1]]
        without = {"history only": lambda n: n.startswith("mean_") or n in raw, "without assets, prices, subscriptions": lambda n: n not in d["x"] or n in ("reds_1", "log_holders", "age"), "without calendar": lambda n: n not in ("month", "week_of_month")}
        for title, test in without.items():
            f[f"ML, {title}"] = learned(d, x[..., [i for i, n in enumerate(names) if test(n)]], lv, years, **size)
        score = ok & between(a, b)
        score &= np.all([~np.isnan(q) for q in f.values()], axis=0)
        out["settings"][str(lv)] = {"scale": [h, s, g], "base": base, "trees": ml.split(", ")[1]}
        say(f"{lv:.0%} forecasts {score.sum()}, dates {score.any(0).sum()}, funds {score.any(1).sum()}, base: {base}, settings {out['settings'][str(lv)]}")
        out[str(lv)] = {"forecasts": int(score.sum()), "dates": int(score.any(0).sum()), "funds": int(score.any(1).sum()), "methods": {n: line(d, n, q, f[base], lv, score) for n, q in f.items()}}
        print(f"{ml} against {base}, by group:", flush=True)
        out[str(lv)]["groups"] = where(d, f[ml], f[base], lv, score, scale)
    json.dump(out, open(f"{folder}/{period}.json", "w"), indent=1, default=float)
    say("done")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
