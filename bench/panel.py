"""From the daily reports to one line per fund and per forecast day (every 5 trading days)."""
import re
import zipfile

import duckdb
import numpy as np
import pandas as pd

STEP = 5
CLASSES = ["Fixed income", "Multimarket", "Equity", "Currency", "Other"]

SQL = """
create table cal as select day, row_number() over (order by day) - 1 as n
    from (select day from d group by day having count(*) > 1000 and dayofweek(day) between 1 and 5);
-- the same line sent twice: keep the biggest. Then add the subclasses of the fund.
create table f as
    select fund, n, sum(assets) as assets, sum(subs) as subs, sum(reds) as reds, sum(holders) as holders, arg_max(price, assets) as price
    from (select * from d qualify row_number() over (partition by fund, day, sub order by assets desc, reds desc) = 1) join cal using (day)
    where fund in (select fund from d group by fund having max(holders) >= 50 and max(assets) >= 1e7)
    group by fund, n having sum(assets) > 0;
create table p as select * from (
    select fund, n, assets, holders,
        sum(reds) over (w range between 1 following and 5 following) as next_reds,
        count(*) over (w range between 1 following and 5 following) as next_days,
        sum(subs) over (w range between 4 preceding and current row) / assets as subs_5,
        sum(subs) over (w range between 19 preceding and current row) / assets as subs_20,
        reds / assets as reds_1,
        price / nullif(first_value(price) over (w range between 5 preceding and 5 preceding), 0) - 1 as return_5,
        price / nullif(first_value(price) over (w range between 60 preceding and 60 preceding), 0) - 1 as return_60,
        assets / nullif(first_value(assets) over (w range between 20 preceding and 20 preceding), 0) - 1 as growth_20,
        count(*) over (w range between unbounded preceding and current row) as age
    from f window w as (partition by fund order by n))
    where n % 5 = 0;
"""
FEATURES = ["subs_5", "subs_20", "reds_1", "return_5", "return_60", "growth_20"]


def fund_class(folder):
    """Class of each fund, from the two public registers. It is the class of today, not the one of the past."""
    old = pd.read_csv(f"{folder}/cad_fi.csv", sep=";", encoding="latin1", dtype=str, quoting=3, usecols=["CNPJ_FUNDO", "CLASSE"]).dropna()
    with zipfile.ZipFile(f"{folder}/registro_fundo_classe.zip") as z:
        new = pd.read_csv(z.open("registro_classe.csv"), sep=";", encoding="latin1", dtype=str, quoting=3, usecols=["CNPJ_Classe", "Classificacao"]).dropna()
    both = pd.concat([old.set_axis(["fund", "name"], axis=1), new.set_axis(["fund", "name"], axis=1)])
    both["fund"] = both["fund"].str.replace(r"\D", "", regex=True).str.zfill(14)
    names = both.drop_duplicates("fund", keep="last").set_index("fund")["name"].str.lower()
    rules = [("renda fixa|curto prazo|referenciado", 0), ("multimercado", 1), ("aç|acoes", 2), ("cambial", 3)]
    out = pd.Series(4, index=names.index)
    for words, k in reversed(rules):
        out[names.str.contains(words)] = k
    return out


def build(folder):
    db = duckdb.connect()
    db.execute(f"create view d as select * from '{folder}/daily/*.parquet'")
    db.execute(SQL)
    p = db.execute("select * from p order by fund, n").df()
    days = db.execute("select n, day from cal where n % 5 = 0 order by n").df()
    funds, row = np.unique(p["fund"], return_inverse=True)
    col = (p["n"] // STEP).to_numpy()
    shape = (len(funds), len(days))

    def grid(values):
        m = np.full(shape, np.nan, dtype="float32")
        m[row, col] = values
        return m

    complete = p["next_days"] == STEP
    raw = (p["next_reds"] / p["assets"]).where(complete)
    keep = (p["holders"] >= 50) & (p["assets"] >= 1e7) & (p["age"] >= 250)
    klass = fund_class(folder).reindex([re.sub(r"\D", "", f).zfill(14) for f in funds]).fillna(4).astype(int).to_numpy()
    counts = {"forecasts possible": int(keep.sum()), "dropped, the fund does not report the 5 next days": int((keep & ~complete).sum()), "redemptions above the assets, set to 100 %": int((keep & (raw > 1)).sum()),
              "funds": len(np.unique(row[keep & complete])), "funds by class": {c: int(n) for c, n in zip(CLASSES, np.bincount(klass[np.unique(row[keep & complete])], minlength=5))}}
    x = {c: grid(p[c].replace([np.inf, -np.inf], np.nan)) for c in FEATURES}
    x["log_assets"], x["log_holders"], x["age"] = grid(np.log(p["assets"])), grid(np.log1p(p["holders"])), grid(p["age"])
    return {"y": grid(raw.clip(0, 1)), "keep": grid(keep.astype(float)) == 1, "x": x, "klass": klass, "days": pd.DatetimeIndex(days["day"]), "counts": counts}
