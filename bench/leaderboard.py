"""python -m bench.leaderboard <folder> : score the pretrained models on the same forecasts and against the same base as the main test."""
import glob
import json
import sys

import numpy as np

from .methods import LEVELS, corrected, own, pooled, recent, zero_groups
from .panel import CLASSES, build
from .run import FROZEN, GROUPS, PERIODS, line
from .score import loss
from .zero_shot import fingerprint


def read(folder, d):
    """Forecasts of each model, put back on the grid of the panel."""
    y, q, about = d["y"], {}, {}
    for file in sorted(glob.glob(f"{folder}/zero_shot_*.npz")):
        z = np.load(file)
        assert np.array_equal(z["panel"][:2], y.shape), f"{file}: not the same panel"
        name = str(z["model"])
        q.setdefault(name, np.full((*y.shape, len(LEVELS)), np.nan, "float32"))[:, z["columns"].astype(int)] = z["q"]
        a = about.setdefault(name, {"revision": str(z["revision"]), "forecasts": 0, "seconds": 0.0, "parts": 0, "parts on exactly the panel of the score": 0})
        assert a["revision"] == str(z["revision"]), f"{file}: two revisions of {name}"
        a["forecasts"], a["seconds"], a["parts"] = a["forecasts"] + int(z["forecasts"]), a["seconds"] + float(z["seconds"]), a["parts"] + 1
        a["parts on exactly the panel of the score"] += int("exact" in z and str(z["exact"]) == fingerprint(d))
    for a in about.values():
        a["forecasts a second, 4 processors"] = a["forecasts"] / max(a["seconds"], 1e-9)
    return q, about


def main(folder):
    d = build(folder)
    y, days = d["y"], d["days"]
    q, about = read(folder, d)
    if not q:
        sys.exit(f"no zero_shot_*.npz in {folder}")
    done = np.all([~np.isnan(v).all((0, 2)) for v in q.values()], axis=0)
    a, b = PERIODS["final"][1]
    final = sorted(set(days.year[done]) & set(range(a, b + 1)))
    years = final or sorted(set(days.year[done]))
    ok = d["keep"] & ~np.isnan(y) & (np.arange(y.shape[1]) >= 60) & np.asarray(np.isin(days.year, years) & (bool(final) | done))
    zeros = zero_groups(d)
    out = {"years": [int(v) for v in years], "models": about}
    for i, lv in enumerate(LEVELS):
        h, s, g = FROZEN[lv]["scale"]
        alone, klass, scaled = own(d, lv), pooled(d, lv), pooled(d, lv, recent(d, h, s), zeros if g == GROUPS[1] else None)
        base = corrected(d, 0.3 * alone + 0.7 * scaled, lv, years)
        same = ok & ~np.isnan(alone) & ~np.isnan(klass) & ~np.isnan(scaled) & ~np.isnan(base)
        f = {"Fund alone": alone, FROZEN[lv]["base"]: base}
        for name, v in q.items():
            short = name.split("/")[1]
            f[short] = np.clip(v[..., i], 0, 1)
            starts = [np.flatnonzero(days.year == year)[0] for year in years]
            if all(not np.isnan(f[short][:, j]).all() for k in starts for j in range(k - 26, k)):
                f[f"{short}, corrected"] = corrected(d, f[short], lv, years)
        f = {n: v for n, v in f.items() if not np.isnan(v[same]).all()}
        score = same & np.all([~np.isnan(v) for v in f.values()], axis=0)
        r = out[str(lv)] = {"forecasts": int(score.sum()), "forecasts with the rules of the main test, this panel": int(same.sum()), "complete": bool(score.sum() == same.sum()), "dates": int(score.any(0).sum()), "funds": int(score.any(1).sum())}
        print(f"{lv:.0%} forecasts {r['forecasts']}, without a limit from one model {int(same.sum()) - r['forecasts']}, dates {r['dates']}, funds {r['funds']}", flush=True)
        r["methods"] = {n: line(d, n, v, base, lv, score) for n, v in f.items()}
        r["by class"] = {}
        for n, v in f.items():
            new, old = np.where(score, loss(y, v, lv), 0), np.where(score, loss(y, base, lv), 0)
            r["by class"][n] = {c: 100 * (1 - new[d["klass"] == k].sum() / old[d["klass"] == k].sum()) for k, c in enumerate(CLASSES) if old[d["klass"] == k].sum() > 0}
    if final == list(range(a, b + 1)):
        # the numbers of the main test are read, not computed again
        main_test = json.load(open("results/final.json"))
        for lv in LEVELS:
            m, r = main_test[str(lv)], out[str(lv)]
            r["main test"] = {n: m["methods"][n] for n in ("Fund alone", FROZEN[lv]["base"], f"Machine learning, {FROZEN[lv]['trees']}")}
            r["forecasts of the main test"] = m["forecasts"]
            r["same forecasts as the main test"] = bool(r["forecasts"] == m["forecasts"] and abs(r["methods"][FROZEN[lv]["base"]]["loss"] - m["methods"][FROZEN[lv]["base"]]["loss"]) < 1e-3)
            print(f"{lv:.0%} same forecasts as the main test: {r['same forecasts as the main test']} ({r['forecasts']} and {m['forecasts']})")
    json.dump(out, open(f"{folder}/zero_shot.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1])
