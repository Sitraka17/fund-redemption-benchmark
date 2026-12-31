"""python -m bench.export <folder> : the table behind the benchmark, one line per fund and per forecast day."""
import sys

import numpy as np
import pandas as pd

from .panel import CLASSES, build


def main(folder):
    d = build(folder)
    keep = d["keep"] & ~np.isnan(d["y"])
    row, col = np.nonzero(keep)
    # the funds are numbered, not named
    t = pd.DataFrame({"fund": np.char.add("F", np.char.zfill(row.astype(str), 5)), "date": d["days"][col].date,
                      "fund_class": pd.Categorical.from_codes(d["klass"][row], CLASSES), "redeemed_next_5_days": d["y"][keep]})
    for name, values in d["x"].items():
        t[name] = values[keep]
    year = pd.DatetimeIndex(t["date"]).year
    t["period"] = np.select([year <= 2019, year <= 2023], ["history", "development"], "final test")
    t.to_parquet(f"{folder}/fund_redemptions_5_days.parquet", index=False, compression="zstd")
    print(t.groupby("period").agg(lines=("fund", "size"), funds=("fund", "nunique"), first=("date", "min"), last=("date", "max")))
    print(t.describe().T.to_string())


if __name__ == "__main__":
    main(sys.argv[1])
